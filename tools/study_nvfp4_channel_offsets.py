"""Compare static per-channel offsets on held-out NVFP4 activation matrices."""
import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from replay_fp4_trajectories import write_csv
from study_fp4_scale_mean import INSPECT, conditioned, layers, reconstruct, trajectories
from study_nvfp4_prescale_mean import reference_activations


BLOCK = 16


def offsets(x):
    values = x.float()
    probabilities = values.new_tensor([.01, .05, .50, .95, .99])
    q01, q05, q50, q95, q99 = torch.cat(
        [torch.quantile(chunk, probabilities, dim=0) for chunk in values.split(512, dim=1)], dim=1
    )
    lo, hi = values.amin(0), values.amax(0)
    mean = values.mean(0)
    midpoint = (q01 + q99) / 2
    center = {
        "direct": torch.zeros_like(mean),
        "mean": mean,
        "median": q50,
        "trimmed_mean_5pct": (
            values.masked_fill((values < q05) | (values > q95), 0).sum(0)
            / ((values >= q05) & (values <= q95)).sum(0).clamp_min(1)
        ),
        "midpoint_p05_p95": (q05 + q95) / 2,
        "midpoint_p01_p99": midpoint,
        "midrange": (lo + hi) / 2,
        "mean_midpoint_blend": (mean + midpoint) / 2,
    }
    bias_channels = mean.abs().topk(min(16, len(mean))).indices
    center["mean_bias16"] = torch.zeros_like(mean).scatter_(0, bias_channels, mean[bias_channels])
    rms = values.square().mean(0).sqrt().clamp_min(1e-12)
    span = (q95 - q05).clamp_min(1e-12)
    imbalance = (q95 + q05 - 2 * q50).abs() / span
    peak = torch.maximum(hi.abs(), lo.abs())
    large = peak.topk(min(16, len(peak))).indices
    features = dict(
        channels=x.shape[-1], calibration_rows=len(x),
        mean_to_rms_median=(mean.abs() / rms).median().item(),
        median_to_mean_distance_median=((q50 - mean).abs() / rms).median().item(),
        p05_p95_tail_imbalance_median=imbalance.median().item(),
        peak_to_rms_median=(peak / rms).median().item(),
        peak16_abs_mean_over_peak_median=(mean[large].abs() / peak[large].clamp_min(1e-12)).median().item(),
    )
    return {key: v.to(x.dtype) for key, v in center.items()}, features


def reconstruction(x, center, scale, backend):
    residual = x - center
    packed_input, count = conditioned(residual, scale)
    quantized = reconstruct(packed_input, backend)[:count]
    return residual, quantized, quantized + center.float() - x.float()


def residual_mean_steps(x, initial, bound, backend, row_weights=None):
    center = initial
    for _ in range(4):
        _, _, error = reconstruction(x, center, bound, backend)
        update = error.mean(0) if row_weights is None else (error * row_weights).sum(0)
        center = (center.float() - update).to(x.dtype)
        yield center


def calibrate_search(x, base, bound, backend):
    """Choose static offsets using actual calibration NVFP4 error at a shared scale."""
    # Holding the quantized reconstruction fixed, its mean residual error is
    # the least-squares adjustment to the current offset.
    candidates = {name: offset for name, offset in base.items() if name != "mean_bias16"}
    for step, correction in enumerate(residual_mean_steps(x, base["mean"], bound, backend)):
        candidates[f"mean_residual_{step + 1}"] = correction

    names = tuple(candidates)
    scores = []
    for offset in candidates.values():
        _, _, error = reconstruction(x, offset, bound, backend)
        scores.append(error.square().reshape(len(x), -1, BLOCK).sum(dim=(0, 2)))
    scores = torch.stack(scores)
    winners = scores.argmin(0)
    centers = torch.stack(tuple(candidates.values())).reshape(len(names), -1, BLOCK)
    blocks = torch.arange(len(winners), device=x.device)
    best = centers[winners, blocks].flatten()

    # Use one channel in each block when building the sparse alternative, so
    # gains for the 16 selected channels are scored in disjoint blocks.
    sparse_terms = torch.stack((base["mean"], best))
    sparse_scores = []
    for estimate in sparse_terms:
        for column in range(BLOCK):
            trial = torch.zeros_like(estimate).view(-1, BLOCK)
            trial[:, column] = estimate.view(-1, BLOCK)[:, column]
            _, _, error = reconstruction(x, trial.flatten(), bound, backend)
            sparse_scores.append(error.square().reshape(len(x), -1, BLOCK).sum(dim=(0, 2)))
    values = torch.stack(sparse_scores)
    best_scores, best_offsets = values.min(0)
    gain = scores[names.index("direct")] - best_scores
    count = min(16, len(gain))
    chosen = gain.topk(count).indices
    chosen = chosen[gain[chosen] > 0]
    selected = best_offsets[chosen]
    column = selected % BLOCK
    sparse = torch.zeros_like(best).view(-1, BLOCK)
    sparse[chosen, column] = sparse_terms.view(2, -1, BLOCK)[selected // BLOCK, chosen, column]

    counts = torch.bincount(winners, minlength=len(names)).tolist()
    return {"residual_mean4": correction, "block_search": best, "block_search16": sparse.flatten()}, {
        name: count for name, count in zip(names, counts)
    }


def calibration_activations(model, observed, batches):
    captured = {name: [] for name in observed}
    mask = None

    def collect(name):
        def hook(module, args):
            value = args[0].flatten(0, 1)
            captured[name].append(value[mask].detach())
        return hook

    hooks = [layer.register_forward_pre_hook(collect(name)) for name, layer in observed.items()]
    for batch in batches:
        attention_mask = batch["mask"]
        mask = attention_mask.flatten().bool()
        positions = attention_mask.cumsum(-1).sub(1).masked_fill(~attention_mask.bool(), 1)
        model(input_ids=batch["tokens"], attention_mask=attention_mask, position_ids=positions,
              use_cache=False, logits_to_keep=1)
    for hook in hooks:
        hook.remove()
    return {name: torch.cat(pieces, dim=0) for name, pieces in captured.items()}


def calibration_decode_activations(model, observed, batches):
    rows = {name: [] for name in observed}
    for batch in batches:
        captures, _ = reference_activations(model, observed, batch)
        for name, stages in captures.items():
            for step, x in stages.items():
                if step < 3:
                    continue
                valid = batch["mask"][:, batch["width"] + step - 3].bool()
                if valid.any():
                    rows[name].append(x.flatten(0, 1)[valid])
    return {name: torch.cat(values) for name, values in rows.items()}


def phase_offsets(full, decode, bound, backend):
    full_mean, decode_mean = full.float().mean(0), decode.float().mean(0)
    balanced = ((full_mean + decode_mean) / 2).to(full.dtype)
    merged = torch.cat((full, decode))
    weights = merged.new_zeros((len(merged), 1), dtype=torch.float32)
    weights[:len(full)] = .5 / len(full)
    weights[len(full):] = .5 / len(decode)
    return {
        "direct": torch.zeros_like(balanced),
        "mean": full_mean.to(full.dtype),
        "residual_mean4": tuple(residual_mean_steps(full, full_mean.to(full.dtype), bound, backend))[-1],
        "decode_mean": decode_mean.to(full.dtype),
        "decode_residual_mean4": tuple(residual_mean_steps(decode, decode_mean.to(full.dtype), bound, backend))[-1],
        "phase_balanced_mean": balanced,
        "phase_balanced_residual_mean4": tuple(residual_mean_steps(merged, balanced, bound, backend, weights))[-1],
    }


def run_one(record, model, observed, heldout_records, phase_calibration):
    tokenizer = AutoTokenizer.from_pretrained(record["model"], local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    batches = [
        trajectories(model, tokenizer, rows, 32) for rows in record["calibration"]
    ]
    calibration = calibration_activations(model, observed, batches)
    if phase_calibration:
        calibration_decode = calibration_decode_activations(model, observed, batches)
    estimates, info, decisions = {}, [], []
    for name, x in calibration.items():
        base, features = offsets(x)
        info.append(dict(layer=name, **features))
        scale = record["profiles"][name]["bounds"][None]
        for backend in ("native", "qdq"):
            if phase_calibration:
                estimates[name, backend] = phase_offsets(x, calibration_decode[name], scale, backend)
                continue
            fitted, chosen = calibrate_search(x, base, scale, backend)
            estimates[name, backend] = base | fitted
            decisions.extend(dict(layer=name, backend=backend, offset=mode, blocks=blocks)
                             for mode, blocks in chosen.items())

    reports = []
    probes = {
        name: layer.weight.detach().index_select(
            0, torch.linspace(0, layer.out_features - 1, 32, device=layer.weight.device).long()).float()
        for name, layer in observed.items()
    }
    for split, samples in heldout_records.items():
        for domain, sample in samples.items():
            captures, _ = reference_activations(model, observed, sample)
            for name, phases in captures.items():
                bound = record["profiles"][name]["bounds"][None]
                for step, activation in phases.items():
                    if step == 1:
                        mask = sample["mask"]
                    elif step == 2:
                        mask = sample["mask"][:, :sample["width"]]
                    else:
                        position = sample["width"] + step - 3
                        mask = sample["mask"][:, position:position + 1]
                    mask = mask.flatten().bool()
                    x = activation.flatten(0, 1)
                    valid = x[mask].float()
                    if not valid.numel():
                        continue
                    denom = valid.square().sum().clamp_min(1e-12)
                    probe = probes[name]
                    output_energy = F.linear(valid, probe).square().sum().clamp_min(1e-12)
                    phase = {1: "full", 2: "prefill"}.get(step, f"decode{step-2}")
                    for backend in ("native", "qdq"):
                        for mode, offset in estimates[name, backend].items():
                            for scale_name, scale in (("fixed_raw", bound), ("dynamic", None)):
                                residual, quantized, error = reconstruction(x, offset, scale, backend)
                                error = error[mask]
                                reports.append(dict(
                                    split=split, domain=domain, layer=name, phase=phase, backend=backend,
                                    scale=scale_name, offset=mode, rows=len(valid), channels=x.shape[-1],
                                    relative_l2=(error.square().sum() / denom).sqrt().item(),
                                    projection_relative_l2=(F.linear(error, probe).square().sum() / output_energy).sqrt().item(),
                                    residual_amax_ratio=(residual.abs().amax() / x.abs().amax().clamp_min(1e-12)).item(),
                                    nonzero_to_zero_fraction=((residual[mask] != 0) & (quantized[mask] == 0)).float().mean().item(),
                                ))
            print(split, domain, "complete", flush=True)
    return estimates, info, decisions, reports


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase-calibration", action="store_true",
                        help="Compare full, decode, and phase-balanced calibration on the validation split.")
    args = parser.parse_args()
    if os.environ.get("METIS_NATIVE_FP4_QUANTIZER") != "te":
        parser.error("set METIS_NATIVE_FP4_QUANTIZER=te")
    torch.backends.cuda.matmul.allow_tf32 = False
    record = torch.load(args.input, map_location="cuda", weights_only=True)
    model = AutoModelForCausalLM.from_pretrained(record["model"], dtype=torch.bfloat16,
                                                local_files_only=True).cuda().eval()
    seen = layers(model)
    inspected = {0, model.config.num_hidden_layers // 2, model.config.num_hidden_layers - 1}
    observed = {name: layer for name, layer in seen.items()
                if int(name.split(".")[2]) in inspected and name.rsplit(".", 1)[-1] in INSPECT}
    heldout = {"pilot": record["samples"]}
    if args.validation:
        validation = torch.load(args.validation, map_location="cuda", weights_only=True)
        assert record["calibration"] == validation["calibration"]
        heldout["validation"] = validation["samples"]
    if args.phase_calibration:
        if not args.validation:
            parser.error("--phase-calibration requires --validation")
        del heldout["pilot"]
    args.output.mkdir(parents=True, exist_ok=True)
    estimates, distribution, decisions, rows = run_one(record, model, observed, heldout, args.phase_calibration)
    for name, data in (("distributions", distribution), ("search-decisions", decisions), ("heldout", rows)):
        if data:
            write_csv(args.output / f"{name}.csv", data)
    torch.save(estimates, args.output / "calibrated-offsets.pt")
    (args.output / "completed.json").write_text(
        json.dumps(dict(model=record["model"], splits=list(heldout), configurations=sorted({r["offset"] for r in rows})),
                   indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
