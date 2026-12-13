"""Capture the single-token Qwen decode forward while leaving sampling eager."""

from functools import wraps

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten
from transformers.cache_utils import StaticCache, StaticLayer


class _StaticKVLayer(StaticLayer):
    def update(self, key_states, value_states, cache_kwargs=None):
        if not self.is_initialized:
            super().lazy_initialization(key_states)
            # Qwen rotary keys can be FP32 while the FP4 value projection returns BF16.
            if self.values.dtype != value_states.dtype:
                self.values = torch.zeros_like(self.values, dtype=value_states.dtype)
                torch._dynamo.mark_static_address(self.values)
        return super().update(key_states, value_states, cache_kwargs)


def _compatible_input(captured, current):
    if isinstance(captured, torch.Tensor):
        return (isinstance(current, torch.Tensor) and captured.shape == current.shape
                and captured.dtype == current.dtype and captured.device == current.device)
    if isinstance(captured, StaticCache):
        return captured is current
    return type(captured) is type(current) and captured == current


def generate_with_cuda_graph(model, generate, *args, graph_stats=None, set_mean_phase=None, **kwargs):
    """Capture once per generation call, after prefill has initialized the KV cache."""
    original_forward = model.forward
    prefilled = False
    graph = None

    @wraps(original_forward)
    def forward(*forward_args, **forward_kwargs):
        nonlocal prefilled, graph, static_leaves, static_spec, output
        ids = forward_kwargs.get("input_ids")
        cache = forward_kwargs.get("past_key_values")
        if not prefilled:
            prefilled = True
            if set_mean_phase is not None:
                set_mean_phase("prefill")
            if isinstance(cache, StaticCache):
                cache.layers[:] = [
                    _StaticKVLayer(layer.max_cache_len)
                    if type(layer) is StaticLayer and not layer.is_initialized else layer
                    for layer in cache.layers
                ]
            return original_forward(*forward_args, **forward_kwargs)
        if set_mean_phase is not None:
            set_mean_phase("decode")
        if (
            forward_args or ids is None or ids.ndim != 2 or ids.shape[1] != 1
            or not ids.is_cuda or not isinstance(cache, StaticCache)
            or forward_kwargs.get("output_hidden_states") or forward_kwargs.get("output_attentions")
        ):
            return original_forward(*forward_args, **forward_kwargs)

        leaves, spec = tree_flatten(forward_kwargs)
        if graph is None:
            static_leaves = [value.clone() if isinstance(value, torch.Tensor) else value for value in leaves]
            static_spec = spec
            static_kwargs = tree_unflatten(static_leaves, static_spec)
            stream = torch.cuda.Stream(device=ids.device)
            current = torch.cuda.current_stream(ids.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                # Warm up libraries and weight caches at the same KV position.
                if set_mean_phase is not None:
                    set_mean_phase("warmup")
                original_forward(**static_kwargs)
            current.wait_stream(stream)
            if set_mean_phase is not None:
                set_mean_phase("decode")
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = original_forward(**static_kwargs)
        else:
            if spec != static_spec or not all(
                _compatible_input(target, value)
                for target, value in zip(static_leaves, leaves, strict=True)
            ):
                return original_forward(**forward_kwargs)
            for target, value in zip(static_leaves, leaves, strict=True):
                if isinstance(target, torch.Tensor):
                    target.copy_(value)
        graph.replay()
        if graph_stats is not None:
            graph_stats["replays"] += 1
        return output

    static_leaves = static_spec = output = None
    had_forward_override = "forward" in vars(model)
    model.forward = forward
    try:
        return generate(*args, **{**kwargs, "cache_implementation": "static", "disable_compile": True})
    finally:
        if set_mean_phase is not None:
            set_mean_phase(None)
        if had_forward_override:
            model.forward = original_forward
        else:
            del model.forward
