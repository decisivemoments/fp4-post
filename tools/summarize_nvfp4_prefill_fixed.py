"""Aggregate prefill-scale variants against matched direct NVFP4 controls."""
import argparse
from collections import defaultdict
import csv
from itertools import zip_longest
import json
from pathlib import Path
from statistics import median

from fp4_logprob_ratios import with_bf16_mae_ratios


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, rows):
    with path.open("w", newline="") as handle:
        output = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        output.writeheader()
        output.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--residual-runs", type=Path)
    parser.add_argument("--additional-runs", type=Path, action="append", default=[])
    parser.add_argument("--additional-residual-runs", type=Path, action="append", default=[])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logprobs, reconstruction = {}, {}
    sources = [(args.runs, 14), (args.residual_runs, 8)]
    for main_root, residual_root in zip_longest(args.additional_runs, args.additional_residual_runs):
        sources.extend(((main_root, 14), (residual_root, 8)))
    for root, count in sources:
        if root is None:
            continue
        for model in sorted(root.iterdir()):
            for backend in ("native", "qdq"):
                folder = model / backend
                modes = json.loads((folder / "completed.json").read_text())["modes"]
                observations = read(folder / "logprobs.csv")
                assert len(observations) == 3 * len(modes) == 3 * count
                for row in observations:
                    key = model.name, row["domain"], backend, row["mode"]
                    assert key not in logprobs
                    logprobs[key] = dict(model=model.name, **row)
                for row in read(folder / "reconstruction.csv"):
                    key = model.name, row["domain"], backend, row["layer"], row["phase"], row["mode"]
                    assert key not in reconstruction
                    reconstruction[key] = row

    paired_logprobs = []
    metrics = ("mismatch_p95", "mismatch_p99", "decode_bf16_mae", "full_bf16_mae")
    comparisons = defaultdict(list)
    for (model, domain, backend, mode), row in logprobs.items():
        ref = logprobs[model, domain, backend, "direct"]
        assert row["tokens"] == ref["tokens"]
        paired_logprobs.append(with_bf16_mae_ratios(row, ref))
        comparisons[backend, mode].append((row, ref))
    write(args.output / "fp4_prefill_logprobs.csv", paired_logprobs)
    rollup = []
    for (backend, mode), group in comparisons.items():
        summary = dict(backend=backend, mode=mode, groups=len(group), tokens=sum(int(row["tokens"]) for row, _ in group))
        for metric in metrics:
            summary[f"median_{metric}"] = median(float(row[metric]) for row, _ in group)
            summary[f"median_ratio_{metric}"] = median(float(row[metric]) / float(ref[metric]) for row, ref in group)
        summary["exact_tokens"] = sum(int(row["absolute_zero_count"]) for row, _ in group)
        summary["max_mismatch"] = max(float(row["mismatch_max"]) for row, _ in group)
        for phase in ("prefill", "decode", "full"):
            summary[f"max_clip_{phase}_ppm"] = max(float(row[f"clip_{phase}_ppm"]) for row, _ in group)
        rollup.append(summary)
    write(args.output / "fp4_prefill_logprob_rollup.csv", rollup)

    errors = defaultdict(list)
    for key, row in reconstruction.items():
        _, _, backend, _, phase, mode = key
        reference = reconstruction[(*key[:-1], "direct")]
        assert row["elements"] == reference["elements"]
        l2 = float(row["relative_l2"])
        group = "decode" if phase.startswith("decode") else phase
        errors[backend, mode, group].append((l2, l2 / float(reference["relative_l2"])))
    write(args.output / "fp4_prefill_reconstruction.csv", [
        dict(backend=backend, mode=mode, phase=phase, pairs=len(values),
             median_relative_l2=median(v[0] for v in values),
             median_ratio_to_direct=median(v[1] for v in values),
             improved_pairs=sum(v[1] < 1 for v in values))
        for (backend, mode, phase), values in sorted(errors.items())
    ])


if __name__ == "__main__":
    main()
