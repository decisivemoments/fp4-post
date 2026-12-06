"""Measure masked SDPA on Qwen2.5-0.5B and Qwen3-0.6B decode shapes."""

import json
from types import SimpleNamespace

import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward


@torch.no_grad()
def main():
    batch, length = 32, 1268
    mask = torch.zeros(batch, 1, 1, length, device="cuda", dtype=torch.bfloat16)
    mask[:, :, :, 1100:] = torch.finfo(mask.dtype).min
    for model, q_heads, kv_heads, head_dim, layers in (
        ("Qwen2.5-0.5B", 14, 2, 64, 24),
        ("Qwen3-0.6B", 16, 8, 128, 28),
    ):
        query = torch.randn(batch, q_heads, 1, head_dim, device="cuda", dtype=torch.bfloat16)
        key = torch.randn(batch, kv_heads, length, head_dim, device="cuda", dtype=torch.bfloat16)
        value = torch.randn_like(key)
        module = SimpleNamespace(num_key_value_groups=q_heads // kv_heads)

        def attend():
            return sdpa_attention_forward(module, query, key, value, mask)

        for _ in range(5):
            attend()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = attend()
        for _ in range(5):
            graph.replay()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(80):
            graph.replay()
        end.record()
        end.synchronize()
        milliseconds = start.elapsed_time(end) / 80
        print(json.dumps(dict(model=model, batch=batch, cache_length=length, q_heads=q_heads, kv_heads=kv_heads,
                              head_dim=head_dim, layers=layers, sdpa_ms_per_layer=milliseconds,
                              layer_scaled_ms_per_token=milliseconds * layers)), flush=True)
        del output


if __name__ == "__main__":
    main()
