"""Ablate per-batch prefill scales and prefill or live activation offsets."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from Metis.Metis import native_fp4
from replay_fp4_trajectories import replay, write_csv
from study_fp4_scale_mean import INSPECT, conditioned, layers, qdq, quantiles, reconstruct
from study_nvfp4_prescale_mean import reference_activations


MODES = {"direct": (None, None, None), "prefill_fixed": ("raw", None, None)}
RESIDUAL_MODES = {}
for width in ("all", 16, 32, 64):
    MODES[f"prefill_fixed_prefill_mean_{width}"] = ("raw", "prefill", width)
    MODES[f"prefill_fixed_local_mean_{width}"] = ("raw", "local", width)
    MODES[f"dynamic_local_mean_{width}"] = (None, "local", width)
    RESIDUAL_MODES[f"prefill_residual_fixed_prefill_mean_{width}"] = ("residual", "prefill", width)
    RESIDUAL_MODES[f"prefill_residual_fixed_local_mean_{width}"] = ("residual", "local", width)


def channel_mean(x, width):
    mean = x.float().mean(0).to(x.dtype)
    if width == "all":
        return mean
    selected = mean.abs().topk(width).indices
    return torch.zeros_like(mean).scatter_(0, selected, mean[selected])


class PrefillProjection(torch.nn.Module):
    def __init__(self, original, name, backend, state):
        super().__init__()
        self.weight = original.weight
        self.bias = original.bias
        self.name = name
        self.backend = backend
        self.state = state
        if backend == "qdq":
            self.compute_weight = qdq(self.weight)
            self.offset_weight = self.compute_weight.float()
        else:
            packed = native_fp4.pack_fp4_operand(self.weight, decode=True)
            self.compute_weight = packed[:3]
            self.offset_weight = packed[3][:original.out_features, :original.in_features]

    def forward(self, value):
        x = value.flatten(0, 1)
        scale_source, mean_source, width = self.state["config"]
        stats = self.state["prefill"]
        phase = self.state["phase"]
        if phase == "prefill" and scale_source:
            mean = channel_mean(x[self.state["prompt_valid"]], width) if mean_source == "prefill" else None
            scale_input = x
            if scale_source == "residual":
                initial_mean = mean if mean is not None else channel_mean(x, width)
                scale_input = x - initial_mean
            bound = scale_input.abs().amax().clamp_min(torch.finfo(x.dtype).tiny)
            correction = self.offset_weight @ mean.float() if mean is not None else None
            stats[self.name] = (bound, mean, correction)
        bound, mean, correction = stats[self.name] if scale_source else (None, None, None)
        if mean_source == "local":
            mean = channel_mean(x, width)
            correction = self.offset_weight @ mean.float()
        residual = x if mean is None else x - mean
        if scale_source:
            self.state["clipped"][phase].append((residual.abs() > bound).sum())
            self.state["elements"][phase] += residual.numel()
        operand, rows = conditioned(residual, bound)
        if self.backend == "qdq":
            result = F.linear(qdq(operand), self.compute_weight)[:rows]
        else:
            result = native_fp4.fp4_mm(operand, self.weight, packed_right=self.compute_weight)[:rows]
        if correction is not None:
            result = (result.float() + correction).to(value.dtype)
        if self.bias is not None:
            result = result + self.bias
        return result.reshape(*value.shape[:2], -1)


def reconstruction_rows(captures, domain, sample, backend, modes):
    rows = []
    width = sample["width"]
    prefix_mask = sample["mask"][:, :width].flatten().bool()
    for layer, phases in captures.items():
        prefill = phases[2].flatten(0, 1)
        bound = prefill.abs().amax().clamp_min(torch.finfo(prefill.dtype).tiny)
        prefill_means = {n: channel_mean(prefill[prefix_mask], n) for n in ("all", 16, 32, 64)}
        residual_bounds = {
            (source, k): (prefill - (
                prefill_means[k] if source == "prefill" else channel_mean(prefill, k)
            )).abs().amax().clamp_min(torch.finfo(prefill.dtype).tiny)
            for scale_source, source, k in modes.values() if scale_source == "residual"
        }
        for step, activation in phases.items():
            if step == 1:
                valid = sample["mask"]
            elif step == 2:
                valid = sample["mask"][:, :width]
            else:
                position = width + step - 3
                valid = sample["mask"][:, position:position + 1]
            mask = valid.flatten().bool()
            x = activation.flatten(0, 1)
            bf16 = x[mask].float()
            if not bf16.numel():
                continue
            energy = bf16.square().sum().clamp_min(1e-12)
            phase = {1: "full", 2: "prefill"}.get(step, f"decode{step-2}")
            local_means = {n: channel_mean(x, n) for n in ("all", 16, 32, 64)}
            for mode, (scale_source, mean_source, k) in modes.items():
                mean = None
                if mean_source == "prefill":
                    mean = prefill_means[k]
                elif mean_source == "local":
                    mean = local_means[k]
                error_input = x if mean is None else x - mean
                if scale_source == "residual":
                    amax = residual_bounds[mean_source, k]
                else:
                    amax = bound if scale_source == "raw" else None
                operand, count = conditioned(error_input, amax)
                restored = reconstruct(operand, backend)[:count][mask]
                if mean is not None:
                    restored = restored + mean.float()
                err = ((restored - bf16).square().sum() / energy).sqrt().item()
                rows.append(dict(domain=domain, backend=backend, layer=layer, phase=phase,
                                 mode=mode, relative_l2=err, elements=bf16.numel()))
    return rows


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("native", "qdq"), required=True)
    parser.add_argument("--residual-bound-only", action="store_true",
                        help="Repeat fixed-scale mean modes with prefill amax measured after centering.")
    args = parser.parse_args()
    if args.backend == "native" and os.environ.get("METIS_NATIVE_FP4_QUANTIZER") != "te":
        parser.error("set METIS_NATIVE_FP4_QUANTIZER=te")
    args.output.mkdir(parents=True, exist_ok=True)
    modes = RESIDUAL_MODES if args.residual_bound_only else MODES
    torch.backends.cuda.matmul.allow_tf32 = False
    saved = torch.load(args.input, map_location="cuda", weights_only=True)
    model = AutoModelForCausalLM.from_pretrained(saved["model"], dtype=torch.bfloat16,
                                                local_files_only=True).cuda().eval()
    samples = saved["samples"]
    originals = layers(model)
    probes = {0, model.config.num_hidden_layers // 2, model.config.num_hidden_layers - 1}
    inspected = {name: layer for name, layer in originals.items()
                 if int(name.split(".")[2]) in probes and name.rsplit(".", 1)[-1] in INSPECT}
    refs, errors = {}, []
    for domain, sample in samples.items():
        captures, refs[domain] = reference_activations(model, inspected, sample)
        errors.extend(reconstruction_rows(captures, domain, sample, args.backend, modes))
        del captures
    write_csv(args.output / "reconstruction.csv", errors)

    state = {}
    for name, layer in originals.items():
        model.set_submodule(name, PrefillProjection(layer, name, args.backend, state))

    def mark_phase(module, args, kwargs):
        length = kwargs["input_ids"].shape[1]
        state["phase"] = "prefill" if length == sample["width"] else "decode" if length == 1 else "full"

    hook = model.register_forward_pre_hook(mark_phase, with_kwargs=True)
    results = []
    for mode, config in modes.items():
        for domain, sample in samples.items():
            state.update(config=config, prefill={}, clipped=defaultdict(list), elements=defaultdict(int),
                         prompt_valid=sample["mask"][:, :sample["width"]].flatten().bool())
            full, decode = replay(model, sample["tokens"], sample["mask"], sample["width"],
                                  "study", {}, prefill_first=True)
            if config[0]:
                assert state["prefill"].keys() == originals.keys()
            valid = sample["valid"].cpu()
            gap = (full - decode).abs()[valid]
            assert gap.isfinite().all()
            bf16_full, bf16_decode = refs[domain]
            p50, p95, p99 = quantiles(gap)
            row = dict(domain=domain, backend=args.backend, mode=mode, tokens=len(gap),
                       mismatch_p50=p50, mismatch_p95=p95, mismatch_p99=p99,
                       mismatch_max=gap.max().item(), absolute_zero_count=int((gap == 0).sum()),
                       full_bf16_mae=(full-bf16_full).abs()[valid].mean().item(),
                       decode_bf16_mae=(decode-bf16_decode).abs()[valid].mean().item())
            for phase in ("prefill", "decode", "full"):
                exceeded = state["clipped"][phase]
                clipped = torch.stack(exceeded).sum().item() if exceeded else 0
                row[f"clip_{phase}_ppm"] = clipped * 1e6 / max(state["elements"][phase], 1)
            results.append(row)
            print(json.dumps(row), flush=True)
            write_csv(args.output / "logprobs.csv", results)
    hook.remove()
    (args.output / "completed.json").write_text(json.dumps({
        "model": saved["model"], "backend": args.backend, "input": str(args.input), "modes": list(modes),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
