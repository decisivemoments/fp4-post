"""Trace the FP32 correction in the native NVFP4 peak-channel bypass."""
import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from Metis.Metis import native_fp4
from probe_fixed_scale_qdq import compare_rows
from replay_fp4_trajectories import replay, write_csv
from study_fp4_scale_mean import conditioned, layers, quantiles


def correction(values, weight, rowwise):
    if not rowwise:
        return F.linear(values, weight)
    result = values.new_zeros((values.shape[0], weight.shape[0]))
    for i in range(values.shape[-1]):
        result.addcmul_(values[:, i:i + 1], weight[:, i])
    return result


class BypassProjection(torch.nn.Module):
    def __init__(self, layer, profile, name, state, *, dynamic_scale=False):
        super().__init__()
        self.weight = layer.weight
        self.bias = layer.bias
        self.channels = profile["peak_channels"]
        self.bound = None if dynamic_scale else profile["bounds"]["bypass16"]
        self.name = name
        self.state = state
        packed = native_fp4.pack_fp4_operand(layer.weight, decode=True)
        self.packed = packed[:3]
        self.correction_weight = packed[3][:layer.out_features].index_select(-1, self.channels).contiguous()
        self.watch = name.startswith(("model.layers.0.", "model.layers.1."))

    def project(self, value, mode):
        flat = value.flatten(0, 1)
        quantized, n = conditioned(flat.index_fill(-1, self.channels, 0), self.bound)
        base = native_fp4.fp4_mm(quantized, self.weight, packed_right=self.packed)[:n]
        if mode == "mask_only":
            compensator = base.new_zeros((1,)).expand_as(base).float()
        elif mode == "rowwise_fused":
            from native_bypass_kernels import rowwise_correction

            selected = flat.index_select(-1, self.channels).float()
            compensator = rowwise_correction(selected, self.correction_weight)
        else:
            selected = flat.index_select(-1, self.channels).float()
            compensator = correction(selected, self.correction_weight, mode == "rowwise_fp32")
        out = (base.float() + compensator).to(value.dtype)
        if self.bias is not None:
            out = out + self.bias
        shape = (*value.shape[:2], -1)
        return base.reshape(shape), compensator.reshape(shape), out.reshape(shape)

    def forward(self, value):
        base, compensation, out = self.project(value, self.state["mode"])
        phase = self.state["phase"]
        if self.watch and phase in ("full", "prefill", "decode1"):
            width = self.state["width"]
            if phase == "full":
                positions = (("full_first", width - 1), ("full_next", width))
            else:
                positions = ((phase, width - 1 if phase == "prefill" else 0),)
            for key, index in positions:
                self.state["capture"][self.name, key] = tuple(
                    x[:, index].clone() for x in (value, base, compensation, out))
        return out


def frozen_inputs(model, replacements, sample):
    captured = {}

    def capture(name):
        def hook(module, args):
            captured[name] = args[0].detach()
        return hook

    original = layers(model)
    hooks = [layer.register_forward_pre_hook(capture(name)) for name, layer in original.items()
             if name.startswith(("model.layers.0.", "model.layers.12."))]
    model(input_ids=sample["tokens"], attention_mask=sample["mask"], use_cache=False, logits_to_keep=1)
    for handle in hooks:
        handle.remove()
    results = []
    pos = sample["width"] - 1
    for layer, value in captured.items():
        module = replacements[layer]
        short = value[:, pos:pos + 1].contiguous()
        for mode in ("fp32_gemm", "rowwise_fp32"):
            long_values = module.project(value, mode)
            short_values = module.project(short, mode)
            for label, a, b in zip(("fp4_main", "fp32_correction", "output"), long_values, short_values):
                results.append(dict(layer=layer, mode=mode, value=label,
                                    **compare_rows(a[:, pos], b[:, 0])))
    return results


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if os.environ.get("METIS_NATIVE_FP4_QUANTIZER") != "te":
        parser.error("set METIS_NATIVE_FP4_QUANTIZER=te")
    torch.backends.cuda.matmul.allow_tf32 = False
    saved = torch.load(args.input, map_location="cuda", weights_only=True)
    model = AutoModelForCausalLM.from_pretrained(saved["model"], dtype=torch.bfloat16,
                                                local_files_only=True).cuda().eval()
    samples = saved["samples"]
    state = dict(phase=None, capture={})
    replacements = {name: BypassProjection(layer, saved["profiles"][name], name, state)
                    for name, layer in layers(model).items()}
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "frozen-inputs.csv", frozen_inputs(model, replacements, samples["deepmath"]))
    references = {
        domain: replay(model, batch["tokens"], batch["mask"], batch["width"], "study", {})
        for domain, batch in samples.items()
    }
    for name, replacement in replacements.items():
        model.set_submodule(name, replacement)

    def position(module, args, kwargs):
        length = kwargs["input_ids"].shape[1]
        if length == sample["tokens"].shape[1]:
            state["phase"] = "full"
        elif length == sample["width"]:
            state["phase"] = "prefill"
        elif state["phase"] == "prefill":
            state["phase"] = "decode1"
        else:
            state["phase"] = None

    hook = model.register_forward_pre_hook(position, with_kwargs=True)
    logprobs, traces = [], []
    for mode in ("fp32_gemm", "rowwise_fp32", "mask_only"):
        for domain, sample in samples.items():
            state.update(mode=mode, width=sample["width"], phase=None)
            full, decode = replay(model, sample["tokens"], sample["mask"], sample["width"], "study", {})
            valid = sample["valid"].cpu()
            gaps = (full - decode).abs()[valid]
            assert gaps.isfinite().all()
            p50, p95, p99 = quantiles(gaps)
            bf16_full, bf16_decode = references[domain]
            row = dict(mode=mode, domain=domain, tokens=len(gaps), mismatch_p50=p50, mismatch_p95=p95,
                       mismatch_p99=p99, mismatch_max=gaps.max().item(), different=int(torch.count_nonzero(gaps)),
                       decode_bf16_mae=(decode - bf16_decode).abs()[valid].mean().item(),
                       full_bf16_mae=(full - bf16_full).abs()[valid].mean().item())
            logprobs.append(row)
            print(json.dumps(row), flush=True)
            for (layer, phase), compared in state["capture"].items():
                if phase not in ("prefill", "decode1"):
                    continue
                reference = "full_first" if phase == "prefill" else "full_next"
                full_side = state["capture"][layer, reference]
                for label, a, b in zip(("input", "fp4_main", "fp32_correction", "output"), full_side, compared):
                    traces.append(dict(mode=mode, domain=domain, comparison=phase, layer=layer,
                                       value=label, **compare_rows(a, b)))
            state["capture"].clear()
    hook.remove()
    write_csv(args.output / "logprobs.csv", logprobs)
    write_csv(args.output / "layer-traces.csv", traces)


if __name__ == "__main__":
    main()
