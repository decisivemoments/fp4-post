"""Measure activation reconstruction and BF16 log-prob MAE on frozen trajectories."""
import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from Metis.Metis.native_fp4 import fp4_mm, pack_fp4_operand
from replay_fp4_trajectories import replay, write_csv
from study_fp4_scale_mean import INSPECT, layers


WIDTHS = (16, 32, 64, "all")


def decode(value):
    rows, cols = value.shape
    return pack_fp4_operand(value, decode=True)[3][:rows, :cols]


class Mean:
    def __init__(self, mode):
        self.mode = mode
        self.total = None
        self.count = 0

    def __call__(self, flat, phase):
        if self.mode == "direct":
            return None
        if self.mode == "moving" and phase != "full":
            total = flat.sum(dim=0, dtype=torch.float32)
            self.total = total if phase == "prefill" else self.total + total
            self.count = len(flat) if phase == "prefill" else self.count + len(flat)
            return (self.total / self.count).to(flat.dtype)
        return flat.float().mean(dim=0).to(flat.dtype)


def center(flat, mean, width, precision):
    if mean is None:
        return flat, None
    if width != "all":
        keep = mean.abs().topk(width).indices
        mean = torch.zeros_like(mean).scatter_(0, keep, mean[keep])
    correction = mean.float()[None]
    if precision == "nvfp4":
        correction = decode(mean[None])
    return flat - mean, correction


class Projection(torch.nn.Module):
    def __init__(self, linear, rank):
        super().__init__()
        self.bias = linear.bias
        self.out_features = linear.out_features
        weight = linear.weight.detach()
        self.u = None
        if rank:
            u, s, v = torch.linalg.svd(weight.float(), full_matrices=False)
            self.u = u[:, :rank].to(weight.dtype)
            self.s = s[:rank].to(weight.dtype)
            low = v[:rank].to(weight.dtype)
            weight = weight - (self.u * self.s) @ low
            self.low, self.low_packed = low, pack_fp4_operand(low, decode=True)
        self.right, self.packed = weight, pack_fp4_operand(weight, decode=True)

    def configure(self, mode, width, precision):
        self.mean = Mean(mode)
        self.width = width
        self.precision = precision

    def project(self, residual, offset, packed_input, weight, packed_weight):
        main = fp4_mm(residual, weight, packed_left=packed_input, packed_right=packed_weight)
        if offset is not None:
            decoded = packed_weight[3][:weight.shape[0], :weight.shape[1]]
            main = (main.float() + F.linear(offset, decoded)).to(main.dtype)
        return main

    def forward(self, value):
        flat = value.flatten(0, 1)
        mean = self.mean(flat, self.phase["value"])
        residual, offset = center(flat, mean, self.width, self.precision)
        packed_input = pack_fp4_operand(residual)
        y = self.project(residual, offset, packed_input, self.right, self.packed)
        if self.bias is not None:
            y = y + self.bias
        if self.u is not None:
            low = self.project(residual, offset, packed_input, self.low, self.low_packed)
            y = y + F.linear(self.s * low, self.u)
        return y.reshape(*value.shape[:-1], self.out_features)


def reference(model, projections, sample, modes, phase):
    selected = {0, model.config.num_hidden_layers // 2, model.config.num_hidden_layers - 1}
    stats = defaultdict(lambda: [0, 0])
    means = {}

    def collect(name):
        def hook(module, args):
            flat = args[0].flatten(0, 1)
            current = phase["value"]
            for mode in modes:
                estimator = means.setdefault((name, mode), Mean(mode))
                mean = estimator(flat, current)
                if current == "decode" and phase["step"] not in (1, 8, 16, 24, 32, 48, 63):
                    continue
                configs = [(0, "none")] if mode == "direct" else [
                    (width, precision) for width in WIDTHS for precision in ("bf16", "nvfp4")
                ]
                for width, precision in configs:
                    residual, offset = center(flat, mean, width, precision)
                    reconstructed = decode(residual)
                    if offset is not None:
                        reconstructed = reconstructed + offset
                    err = (reconstructed - flat.float()).abs().sum()
                    record = stats[mode, width, precision, current]
                    record[0] = record[0] + err
                    record[1] += flat.numel()
        return hook

    handles = [layer.register_forward_pre_hook(collect(name)) for name, layer in projections.items()
               if int(name.split(".")[2]) in selected and name.rsplit(".", 1)[-1] in INSPECT]
    refs = replay_sample(model, sample)
    for handle in handles:
        handle.remove()
    return refs, [
        dict(mean_mode=mode, width=width, mean_precision=precision, phase=current,
             elements=count, activation_mae=float(error / count))
        for (mode, width, precision, current), (error, count) in stats.items()
    ]


def replay_sample(model, sample):
    return replay(model, sample["tokens"], sample["mask"], sample["width"], "study", {})


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    started = monotonic()
    saved = torch.load(args.input, map_location="cuda", weights_only=True)
    samples = saved["samples"]
    if args.smoke:
        domain, sample = next(iter(samples.items()))
        stop = sample["width"] + 3
        samples = {domain: dict(sample, tokens=sample["tokens"][:, :stop],
                                mask=sample["mask"][:, :stop], valid=sample["valid"][:, :3])}

    model = AutoModelForCausalLM.from_pretrained(
        saved["model"], dtype=torch.bfloat16, local_files_only=True,
    ).cuda().eval()
    originals = layers(model)
    phase = {}
    refs, rows, reconstruction = {}, [], []
    configs = {
        "direct": [("direct", 0, "none")] + [
            ("moving", width, p) for width in WIDTHS for p in ("bf16", "nvfp4")
        ],
        "svd": [(mode, width, p) for mode in ("dynamic", "moving")
                for width in WIDTHS for p in ("bf16", "nvfp4")],
    }
    if args.smoke:
        configs = {weight: [c for c in cases if c[1] in (0, 16)] for weight, cases in configs.items()}
    total = len(samples) * sum(map(len, configs.values()))

    def progress(event, **fields):
        elapsed = monotonic() - started
        rate = (monotonic() - replay_start) / len(rows) if rows else None
        print(json.dumps(dict(time=datetime.now().astimezone().isoformat(),
                              event=event, done=len(rows), total=total, elapsed_s=round(elapsed, 1),
                              eta_s=round((total-len(rows))*rate, 1) if rate is not None else None,
                              **fields)), flush=True)

    def mark_phase(module, inputs, kwargs):
        if not kwargs["use_cache"]:
            phase.update(value="full", step=0)
        elif kwargs.get("past_key_values") is None:
            phase.update(value="prefill", step=0)
        else:
            phase.update(value="decode", step=phase["step"] + 1)

    model.register_forward_pre_hook(mark_phase, with_kwargs=True)
    replay_start = monotonic()
    progress("reference_start", model=saved["model"])
    for domain, sample in samples.items():
        refs[domain], records = reference(model, originals, sample, ("direct", "dynamic", "moving"), phase)
        reconstruction.extend(dict(domain=domain, **record) for record in records)
        progress("reference_done", domain=domain)
    write_csv(args.output / "reconstruction.csv", reconstruction)
    replay_start = monotonic()

    for weight_mode, cases in configs.items():
        progress("pack_start", weight=weight_mode)
        wrapped = {}
        for name, linear in originals.items():
            layer = Projection(linear, args.rank if weight_mode == "svd" else 0)
            layer.phase = phase
            wrapped[name] = layer
            model.set_submodule(name, layer)
        progress("pack_done", weight=weight_mode)

        for mode, width, precision in cases:
            for layer in wrapped.values():
                layer.configure(mode, width, precision)
            for domain, sample in samples.items():
                full, incremental = replay_sample(model, sample)
                ref_full, ref_decode = refs[domain]
                valid = sample["valid"].cpu()
                err_full = (full - ref_full).abs()[valid]
                err_decode = (incremental - ref_decode).abs()[valid]
                assert err_full.numel() and err_full.isfinite().all() and err_decode.isfinite().all()
                result = dict(domain=domain, weight=weight_mode, mean_mode=mode, width=width,
                              mean_precision=precision, tokens=int(valid.sum()),
                              full_bf16_mae=float(err_full.mean()), decode_bf16_mae=float(err_decode.mean()))
                rows.append(result)
                write_csv(args.output / "logprobs.csv", rows)
                progress("replay_done", **result)
        for name, linear in originals.items():
            model.set_submodule(name, linear)
        wrapped.clear()
        del layer
    (args.output / "completed.json").write_text(json.dumps(dict(model=saved["model"], rank=args.rank, rows=len(rows))))
    progress("complete")


if __name__ == "__main__":
    main()
