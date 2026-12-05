"""Compare activation centering before and after NVFP4 global normalization."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from Metis.Metis import native_fp4
from replay_fp4_trajectories import replay, write_csv
from study_fp4_scale_mean import INSPECT, conditioned, layers, qdq, quantiles, reconstruct, trajectories


FP4_RANGE = 448 * 6
MODES = (
    "fixed", "local_mean", "fixed_local_mean", "fixed_raw_local_mean",
    "fixed_fp32_pre_local_mean", "fixed_prescale_local_mean",
    "fixed_raw_mean_bias16", "fixed_prescale_mean_bias16",
    "rawscale_local_mean", "prescale_local_mean",
)


def centering(x, profile, mode, measure_zeros=False):
    bound = profile["bounds"][None]
    g = None
    zeros = torch.zeros((), dtype=torch.long, device=x.device)
    if mode == "fixed":
        residual, offset = x, None
    elif mode in ("fixed_raw_mean_bias16", "fixed_prescale_mean_bias16"):
        offset = profile["means"]["bias16"]
        if mode == "fixed_prescale_mean_bias16":
            g = bound.float() / FP4_RANGE
            residual = (x.float() / g - offset.float() / g).to(x.dtype)
        else:
            residual = x - offset
    elif mode in ("fixed_fp32_pre_local_mean", "fixed_prescale_local_mean", "prescale_local_mean"):
        if mode == "prescale_local_mean":
            bound = x.abs().amax().clamp_min(torch.finfo(x.dtype).tiny)
        g = bound.float() / FP4_RANGE
        x_float = x.float()
        if mode == "fixed_fp32_pre_local_mean":
            offset = x_float.mean(0)
            residual = ((x_float - offset) / g).to(x.dtype)
        else:
            normalized = x_float / g
            normalized_mean = normalized.mean(0)
            offset = normalized_mean * g
            residual = (normalized - normalized_mean).to(x.dtype)
            if measure_zeros:
                zeros = ((x_float != 0) & (normalized == 0)).sum()
    else:
        offset = x.float().mean(0).to(x.dtype)
        residual = x - offset
        if mode == "local_mean":
            bound = None
        elif mode == "fixed_local_mean":
            bound = profile["bounds"]["local"]
        elif mode == "rawscale_local_mean":
            bound = x.abs().amax().clamp_min(torch.finfo(x.dtype).tiny)
    if g is not None:
        bound = x.new_tensor(FP4_RANGE)
    return residual, offset, bound, g, zeros


class CenteredProjection(torch.nn.Module):
    def __init__(self, linear, profile, backend, state):
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias
        self.profile = profile
        self.backend = backend
        self.state = state
        if backend == "qdq":
            self.packed_weight = qdq(self.weight)
            self.correction_weight = self.packed_weight.float()
        else:
            packed = native_fp4.pack_fp4_operand(self.weight, decode=True)
            self.packed_weight = packed[:3]
            self.correction_weight = packed[3][:linear.out_features, :linear.in_features]

    def forward(self, value):
        mode = self.state["mode"]
        residual, offset, bound, factor, _ = centering(value.flatten(0, 1), self.profile, mode)
        if bound is not None:
            self.state["clips"].append((residual.abs() > bound).sum())
            self.state["elements"] += residual.numel()
        operand, count = conditioned(residual, bound)
        if self.backend == "qdq":
            activation = qdq(operand)
            if factor is not None:
                activation = (activation.float() * factor).to(value.dtype)
            result = F.linear(activation, self.packed_weight)[:count]
        else:
            packed = native_fp4.pack_fp4_operand(operand)
            if factor is not None:
                packed = (*packed[:2], packed[2] * factor)
            result = native_fp4.fp4_mm(operand, self.weight, packed_left=packed,
                                      packed_right=self.packed_weight)[:count]
        if offset is not None:
            result = (result.float() + self.correction_weight @ offset.float()).to(value.dtype)
        if self.bias is not None:
            result = result + self.bias
        return result.reshape(*value.shape[:2], -1)


def calibrate_local_bound(model, originals, record):
    model_path = record["model"]
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    batches = [trajectories(model, tokenizer, rows, 32) for rows in record["calibration"]]
    profiles = record["profiles"]

    def observe(name):
        def collect(module, args):
            x = args[0].flatten(0, 1)
            residual = x - x.float().mean(0).to(x.dtype)
            bound = residual.abs().amax()
            previous = profiles[name]["bounds"].get("local")
            profiles[name]["bounds"]["local"] = bound if previous is None else torch.maximum(previous, bound)
        return collect

    handles = [outer.register_forward_pre_hook(observe(name)) for name, outer in originals.items()]
    for batch in batches:
        mask = batch["mask"]
        positions = mask.cumsum(-1).sub(1).masked_fill(~mask.bool(), 1)
        model(input_ids=batch["tokens"], attention_mask=mask, position_ids=positions,
              use_cache=False, logits_to_keep=1)
    for handle in handles:
        handle.remove()


def reference_activations(model, originals, sample):
    selected = {0, model.config.num_hidden_layers // 2, model.config.num_hidden_layers - 1}
    captures = defaultdict(dict)
    step = 0

    def progress(module, args, kwargs):
        nonlocal step
        step += 1

    def collect(name):
        def hook(module, args):
            if step in (1, 2, 3, 10, 18, 26):
                captures[name][step] = args[0].detach()
        return hook

    handles = [model.register_forward_pre_hook(progress, with_kwargs=True)]
    handles += [layer.register_forward_pre_hook(collect(name)) for name, layer in originals.items()
                if int(name.split(".")[2]) in selected and name.rsplit(".", 1)[-1] in INSPECT]
    logprobs = replay(model, sample["tokens"], sample["mask"], sample["width"], "study", {})
    for handle in handles:
        handle.remove()
    return captures, logprobs


def reconstruction_rows(captures, domain, sample, profiles, backend):
    rows = []
    width = sample["width"]
    for name, stages in captures.items():
        for step, activation in stages.items():
            if step in (1, 2):
                mask = sample["mask"][:, :activation.shape[1]]
            else:
                position = width + step - 3
                mask = sample["mask"][:, position:position + 1]
            mask = mask.flatten().bool()
            x = activation.flatten(0, 1)
            orig = x[mask].float()
            if orig.numel() == 0:
                continue
            energy = orig.square().sum().clamp_min(1e-12)
            for mode in MODES:
                residual, offset, bound, factor, zeros = centering(x, profiles[name], mode, measure_zeros=True)
                conditioned_input, count = conditioned(residual, bound)
                decoded = reconstruct(conditioned_input, backend)[:count][mask]
                erased = ((residual[mask] != 0) & (decoded == 0)).float().mean().item()
                if factor is not None:
                    decoded = decoded * factor
                if offset is not None:
                    decoded = decoded + offset.float()
                rows.append(dict(domain=domain, layer=name, phase={1: "full", 2: "prefill"}.get(step, f"decode{step-2}"),
                                 backend=backend, mode=mode,
                                 relative_l2=((decoded - orig).square().sum() / energy).sqrt().item(),
                                 normalized_nonzero_to_zero=int(zeros), quantization_nonzero_to_zero_fraction=erased,
                                 elements=orig.numel()))
    return rows


def native_zero_stages(captures, domain, sample, profiles):
    rows = []
    for name, stages in captures.items():
        for step, activation in stages.items():
            if step not in (1, 3):
                continue
            width = activation.shape[-1]
            x = activation.flatten(0, 1)
            mask = sample["mask"].flatten().bool() if step == 1 else sample["mask"][:, sample["width"]].bool()
            factor = profiles[name]["bounds"][None].float() / FP4_RANGE
            normalized = x[mask].float() / factor
            lost_after_global_scale = ((x[mask] != 0) & (normalized == 0)).sum().item()
            for mode in ("fixed", "fixed_prescale_local_mean"):
                residual, _, bound, _, _ = centering(x, profiles[name], mode)
                operand, count = conditioned(residual, bound)
                padded = F.pad(operand, (0, (-width) % 64, 0, (-len(operand)) % 16))
                packed = native_fp4._te_quantizer(padded.device, False)(padded)
                bytes_ = packed._rowwise_data[:count, :width // 2].view(torch.uint8)[mask]
                magnitudes = torch.stack((bytes_ & 7, (bytes_ >> 4) & 7), dim=-1).reshape(-1, width)
                block_scales = packed._rowwise_scale_inv[:count, :width // 16].view(torch.float8_e4m3fn)
                block_zero = (block_scales[mask].float() == 0).repeat_interleave(16, dim=-1)
                nonzero = operand[:count][mask] != 0
                rows.append(dict(domain=domain, layer=name, phase="full" if step == 1 else "decode1", mode=mode,
                                 elements=magnitudes.numel(), normalized_nonzero_to_zero=lost_after_global_scale,
                                 e2m1_zero_with_nonzero_scale=((magnitudes == 0) & ~block_zero & nonzero).sum().item(),
                                 e4m3_zero_with_nonzero_operand=(block_zero & nonzero).sum().item()))
    return rows


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--backend", required=True, choices=("qdq", "native"))
    parser.add_argument("--zero-stages-only", action="store_true")
    args = parser.parse_args()
    if args.zero_stages_only and args.backend != "native":
        parser.error("--zero-stages-only requires --backend native")
    if os.environ.get("METIS_NATIVE_FP4_QUANTIZER") != "te" and args.backend == "native":
        parser.error("set METIS_NATIVE_FP4_QUANTIZER=te")
    torch.backends.cuda.matmul.allow_tf32 = False
    record = torch.load(args.input, map_location="cuda", weights_only=True)
    model = AutoModelForCausalLM.from_pretrained(record["model"], dtype=torch.bfloat16,
                                                local_files_only=True).cuda().eval()
    originals = layers(model)
    profiles, samples = record["profiles"], record["samples"]
    args.output.mkdir(parents=True, exist_ok=True)
    if args.zero_stages_only:
        rows = []
        for domain, sample in samples.items():
            captures, _ = reference_activations(model, originals, sample)
            rows.extend(native_zero_stages(captures, domain, sample, profiles))
        write_csv(args.output / "zero-stages.csv", rows)
        return

    calibrate_local_bound(model, originals, record)

    errors, references = [], {}
    for domain, sample in samples.items():
        captures, references[domain] = reference_activations(model, originals, sample)
        errors.extend(reconstruction_rows(captures, domain, sample, profiles, args.backend))
        del captures
    write_csv(args.output / "reconstruction.csv", errors)

    state = {}
    for name, layer in originals.items():
        model.set_submodule(name, CenteredProjection(layer, profiles[name], args.backend, state))
    results = []
    for mode in MODES:
        for domain, sample in samples.items():
            state.update(mode=mode, clips=[], elements=0)
            full, decode = replay(model, sample["tokens"], sample["mask"], sample["width"], "study", {})
            ref_full, ref_decode = references[domain]
            valid = sample["valid"].cpu()
            gap = (full - decode).abs()[valid]
            assert gap.isfinite().all()
            p50, p95, p99 = quantiles(gap)
            clips = int(torch.stack(state["clips"]).sum()) if state["clips"] else 0
            row = dict(backend=args.backend, mode=mode, domain=domain, tokens=len(gap),
                       mismatch_p50=p50, mismatch_p95=p95, mismatch_p99=p99, mismatch_max=gap.max().item(),
                       full_bf16_mae=(full-ref_full).abs()[valid].mean().item(),
                       decode_bf16_mae=(decode-ref_decode).abs()[valid].mean().item(),
                       clip_ppm=clips / max(state["elements"], 1) * 1e6)
            results.append(row)
            print(json.dumps(row), flush=True)
            write_csv(args.output / "logprobs.csv", results)
    (args.output / "completed.json").write_text(json.dumps(dict(model=record["model"], backend=args.backend,
                                                               input=str(args.input), modes=MODES), indent=2) + "\n")


if __name__ == "__main__":
    main()
