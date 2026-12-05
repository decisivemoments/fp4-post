"""Locate the first divergence in a fixed-global-scale NVFP4 replay."""
import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from Metis.Metis import native_fp4
from replay_fp4_trajectories import replay, write_csv
from study_fp4_scale_mean import AblationLinear, conditioned, layers, qdq, quantiles


def compare_rows(left, right):
    delta = (left.float() - right.float()).abs()
    return dict(different=int(torch.count_nonzero(delta)), elements=delta.numel(), abs_max=delta.max().item())


def isolated_projection(model, sample, profiles):
    """Replay one frozen target row in two matrix heights using exactly the same operands."""
    selected = {name: layer for name, layer in layers(model).items()
                if name.startswith("model.layers.0.") or name.startswith("model.layers.12.")}
    captures = {}

    def capture(name):
        def hook(module, args):
            if name not in captures:
                captures[name] = args[0].detach()
        return hook

    hooks = [layer.register_forward_pre_hook(capture(name)) for name, layer in selected.items()]
    model(input_ids=sample["tokens"], attention_mask=sample["mask"], use_cache=False, logits_to_keep=1)
    for handle in hooks:
        handle.remove()

    results = []
    for name, layer in selected.items():
        matrix = captures[name]
        position = sample["width"] - 1
        target = matrix[:, position].contiguous()
        flat = matrix.flatten(0, 1)
        row_ids = torch.arange(matrix.shape[0], device=matrix.device) * matrix.shape[1] + position
        bound = profiles[name]["bounds"][None]
        large, _ = conditioned(flat, bound)
        small, count = conditioned(target, bound)
        q_large, q_small, weight = qdq(large), qdq(small), qdq(layer.weight)
        qdq_operands = compare_rows(q_large[row_ids], q_small[:count])
        assert qdq_operands["different"] == 0
        for method in ("qdq_bf16", "qdq_bf16_strict", "qdq_fp32", "native"):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = method != "qdq_bf16_strict"
            operands = qdq_operands
            if method == "native":
                packed = native_fp4.pack_fp4_operand(layer.weight)
                large_packed = native_fp4.pack_fp4_operand(large, decode=True)
                small_packed = native_fp4.pack_fp4_operand(small, decode=True)
                operands = compare_rows(large_packed[3][row_ids, :large.shape[-1]],
                                        small_packed[3][:count, :small.shape[-1]])
                assert operands["different"] == 0
                a = native_fp4.fp4_mm(large, layer.weight, packed_left=large_packed, packed_right=packed)[row_ids]
                b = native_fp4.fp4_mm(small, layer.weight, packed_left=small_packed, packed_right=packed)[:count]
            elif method == "qdq_fp32":
                a = F.linear(q_large.float(), weight.float())[row_ids].bfloat16()
                b = F.linear(q_small.float(), weight.float())[:count].bfloat16()
            else:
                a = F.linear(q_large, weight)[row_ids]
                b = F.linear(q_small, weight)[:count]
            results.append(dict(layer=name, method=method, dequantized_input_different=operands["different"],
                                **compare_rows(a, b)))
    return results


class MeasuredLinear(AblationLinear):
    def __init__(self, linear, profile, method, name, state, capture):
        super().__init__(linear, profile, "native" if method == "native" else "qdq", state)
        self.method = method
        self.name = name
        self.capture = capture

    def forward(self, value):
        if self.method == "qdq_fp32":
            if self.cached is None:
                self.cached = qdq(self.weight).float()
            operand, count = conditioned(value.flatten(0, 1), self.profile["bounds"][None])
            output = F.linear(qdq(operand).float(), self.cached)[:count].to(value.dtype)
            if self.bias is not None:
                output = output + self.bias
            output = output.reshape(*value.shape[:-1], self.weight.shape[0])
        else:
            output = super().forward(value)
        if self.capture is not None and self.state["phase"] in ("full", "prefill", "decode1"):
            phase = self.state["phase"]
            index = self.state["width"] - 1 if phase != "decode1" else 0
            self.capture[self.name, phase] = (value[:, index].clone(), output[:, index].clone())
            if phase == "full":
                self.capture[self.name, "full_next"] = (value[:, index + 1].clone(), output[:, index + 1].clone())
        return output


def full_replay(model, samples, profiles):
    results, mismatches = [], []
    originals = layers(model)
    methods = ("bf16", "qdq_bf16", "qdq_bf16_strict", "qdq_fp32", "native")
    for method in methods:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = method != "qdq_bf16_strict"
        state = dict(mode="fixed")
        captures = {}
        if method != "bf16":
            for name, layer in originals.items():
                watched = name.startswith(("model.layers.0.", "model.layers.1.")) or name == "model.layers.12.mlp.down_proj"
                model.set_submodule(name, MeasuredLinear(layer, profiles[name], method, name,
                                                       state, captures if watched else None))

        def before(module, args, kwargs):
            length = kwargs["input_ids"].shape[1]
            if length == sample["tokens"].shape[1]:
                state["phase"] = "full"
            elif length == sample["width"]:
                state["phase"] = "prefill"
            elif state["phase"] == "prefill":
                state["phase"] = "decode1"
            else:
                state["phase"] = "decode_later"

        hook = model.register_forward_pre_hook(before, with_kwargs=True)
        for domain, sample in samples.items():
            state.update(width=sample["width"], clipped=[], elements=0, phase=None)
            full, decode = replay(model, sample["tokens"], sample["mask"], sample["width"], "study", {})
            gaps = (full - decode).abs()[sample["valid"]]
            p50, p95, p99 = quantiles(gaps)
            row = dict(domain=domain, method=method, tokens=len(gaps), p50=p50, p95=p95, p99=p99,
                       maximum=gaps.max().item(), different=int(torch.count_nonzero(gaps)))
            mismatches.append(row)
            print(json.dumps(row), flush=True)
            for name, phase in captures:
                if phase not in ("prefill", "decode1"):
                    continue
                reference = "full" if phase == "prefill" else "full_next"
                for value, a, b in zip(("input", "output"), captures[name, reference], captures[name, phase]):
                    results.append(dict(domain=domain, method=method, layer=name, comparison=phase, value=value,
                                        **compare_rows(a, b)))
            captures.clear()
        hook.remove()
        for name, layer in originals.items():
            model.set_submodule(name, layer)
    return mismatches, results


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("METIS_NATIVE_FP4_QUANTIZER") != "te":
        parser.error("set METIS_NATIVE_FP4_QUANTIZER=te")
    torch.backends.cuda.matmul.allow_tf32 = False
    record = torch.load(args.input, map_location="cuda", weights_only=True)
    samples = record["samples"]
    for sample in samples.values():
        sample["valid"] = sample["valid"].cpu()
    model = AutoModelForCausalLM.from_pretrained(record["model"], dtype=torch.bfloat16,
                                                local_files_only=True).cuda().eval()
    args.output.mkdir(parents=True, exist_ok=True)
    isolated = isolated_projection(model, samples["deepmath"], record["profiles"])
    write_csv(args.output / "isolated-projections.csv", isolated)
    mismatches, captured = full_replay(model, samples, record["profiles"])
    write_csv(args.output / "logprobs.csv", mismatches)
    write_csv(args.output / "layer-traces.csv", captured)


if __name__ == "__main__":
    main()
