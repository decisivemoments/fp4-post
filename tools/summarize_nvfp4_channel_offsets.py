"""Aggregate paired held-out comparisons for static NVFP4 channel offsets."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def save(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect(root):
    values, distributions, selections = {}, [], []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        model = folder.name
        metadata = json.loads((folder / "completed.json").read_text())
        for row in read(folder / "heldout.csv"):
            key = tuple(row[k] for k in ("split", "domain", "layer", "phase", "backend", "scale", "offset"))
            assert (model, *key) not in values
            values[model, *key] = row
        for source, destination in (("distributions.csv", distributions), ("search-decisions.csv", selections)):
            path = folder / source
            if path.is_file():
                destination.extend(dict(model=model, **row) for row in read(path))
        for split in metadata["splits"]:
            assert any(key[:2] == (model, split) for key in values)
    return values, distributions, selections


def summarize(values, per_model):
    groups = defaultdict(list)
    for key, row in values.items():
        model, split, _, _, phase, backend, scale, method = key
        phase = "decode" if phase.startswith("decode") else phase
        group = (split, backend, scale, phase, method)
        if per_model:
            group = (model, *group)
        single = values[(*key[:-1], "direct")]
        mean = values[(*key[:-1], "mean")]
        baseline = values[(*key[:-1], "mean_bias16")] if method == "block_search16" else mean
        error = float(row["relative_l2"])
        projection_error = float(row["projection_relative_l2"])
        groups[group].append((error, error / float(single["relative_l2"]),
                              error / float(baseline["relative_l2"]),
                              projection_error / float(baseline["projection_relative_l2"]),
                              float(row["residual_amax_ratio"]),
                              float(row["nonzero_to_zero_fraction"])))
    rows = []
    for key, group in sorted(groups.items()):
        split, backend, scale, phase, method = key[-5:]
        models = {"model": key[0]} if per_model else {}
        errors, direct, base, prediction, amax, zeros = zip(*group)
        rows.append(dict(**models, split=split, backend=backend, scale=scale, phase=phase, offset=method,
                         comparisons=len(group), median_relative_l2=median(errors),
                         median_ratio_to_direct=median(direct), median_ratio_to_mean_baseline=median(base),
                         improved_vs_mean_baseline=sum(v < 1 for v in base),
                         median_projection_ratio_to_mean_baseline=median(prediction),
                         median_amax_ratio_to_direct=median(amax), median_quant_zero_fraction=median(zeros)))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    values, distributions, decisions = collect(args.runs)
    prefix = "fp4_channel_offsets_phase" if args.phase else "fp4_channel_offsets"
    save(args.output / f"{prefix}_rollup.csv", summarize(values, per_model=False))
    save(args.output / f"{prefix}_by_model.csv", summarize(values, per_model=True))
    if decisions:
        save(args.output / f"{prefix}_distributions.csv", distributions)
        save(args.output / f"{prefix}_search.csv", decisions)


if __name__ == "__main__":
    main()
