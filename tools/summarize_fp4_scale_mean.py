"""Summarize the held-out scale/mean study and check matched replay cohorts."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

from fp4_logprob_ratios import with_bf16_mae_ratios


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def cohorts(root, output):
    baseline = sorted(path for path in root.iterdir()
                      if path.is_dir() and path.name not in {"bypass", "validation", "shape-control", "summary"}
                      and path.resolve() != output)
    for main in baseline:
        yield "pilot", main
        yield "bypass", root / "bypass" / main.name
    for validation in sorted((root / "validation").iterdir()):
        yield "validation", validation
    for control in sorted((root / "shape-control").iterdir()):
        yield "shape-control", control


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--additional-runs", type=Path, action="append", default=[],
                        help="Append a complete run directory in chronological order.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logprobs, sources, errors = {}, {}, {}
    output = args.output.resolve()
    all_cohorts = (
        (root, study, folder)
        for root in (args.runs, *args.additional_runs)
        for study, folder in cohorts(root, output)
    )
    for root, study, folder in all_cohorts:
        metadata = json.loads((folder / "completed.json").read_text())
        model = folder.name
        expected = 3 * (1 + len(metadata["modes"]) + len(metadata["native_modes"]))
        observations = read(folder / "logprob-summary.csv")
        if len(observations) != expected:
            raise ValueError(f"{folder}: expected {expected} evaluations, found {len(observations)}")
        joined_study = "pilot" if study in {"bypass", "shape-control"} else study
        for row in observations:
            key = joined_study, model, row["domain"], row["backend"], row["mode"]
            if key in logprobs:
                previous = logprobs[key]
                common = set(row) & set(previous)
                if not all(row[field] == previous[field] for field in common):
                    raise ValueError(f"Repeated control produced a different result: {key}")
                if root != args.runs:
                    for field in ("mismatch_max", "near_exact_fraction"):
                        if row.get(field):
                            previous.setdefault(field, row[field])
                continue
            logprobs[key] = dict(study=joined_study, model=model, **row)
        if study in {"pilot", "validation"}:
            for row in read(folder / "amax-sources.csv"):
                key = study, model, row["domain"], row["layer"], row["phase"]
                sources.setdefault(key, row)
        for row in read(folder / "reconstruction.csv"):
            key = joined_study, model, row["domain"], row["layer"], row["phase"], row["backend"], row["mode"]
            errors.setdefault(key, row)

    # Early pilot logs predate the additional maximum and per-token equality fields.
    for row in logprobs.values():
        row.setdefault("mismatch_max", "")
        row.setdefault("near_exact_fraction", "")
    paired_logprobs = []
    metrics = ("mismatch_p95", "mismatch_p99", "decode_bf16_mae", "full_bf16_mae")
    relative = defaultdict(lambda: defaultdict(list))
    clippings = defaultdict(list)
    for (study, model, domain, backend, mode), row in logprobs.items():
        reference = logprobs[study, model, domain, backend, "direct"]
        paired_logprobs.append(with_bf16_mae_ratios(row, reference))
        if mode == "direct":
            continue
        group = study, backend, mode
        for metric in metrics:
            initial = float(reference[metric])
            if initial:
                relative[group][metric].append(float(row[metric]) / initial)
        clippings[group].append(float(row["clip_fraction"]) * 1e6)
    write(args.output / "fp4_scale_mean_logprobs.csv", paired_logprobs)
    rollup = []
    for (study, backend, mode), group in sorted(relative.items()):
        row = dict(study=study, backend=backend, mode=mode, pairs=len(clippings[study, backend, mode]),
                   max_clip_ppm=max(clippings[study, backend, mode]))
        for metric in metrics:
            ratios = group[metric]
            row[f"{metric}_median_ratio"] = median(ratios)
            row[f"{metric}_improved_pairs"] = sum(ratio < 1 for ratio in ratios)
        rollup.append(row)
    write(args.output / "fp4_scale_mean_logprob_rollup.csv", rollup)

    relative = defaultdict(list)
    aggregates = defaultdict(list)
    for (study, model, domain, layer, phase, backend, mode), row in errors.items():
        initial = float(errors[study, model, domain, layer, phase, backend, "direct"]["relative_l2"])
        if initial:
            phase_group = "decode" if phase.startswith("decode") else phase
            group = study, model, phase_group, backend, mode
            value = float(row["relative_l2"])
            relative[group].append(value / initial)
            aggregates[group].append(value)
    write(args.output / "fp4_scale_mean_reconstruction.csv", [
        dict(study=study, model=model, phase=phase, backend=backend, mode=mode,
             comparisons=len(values), median_relative_l2=median(aggregates[study, model, phase, backend, mode]),
             median_ratio_to_direct=median(values), improved=sum(value < 1 for value in values))
        for (study, model, phase, backend, mode), values in sorted(relative.items())
    ])

    full_rows = []
    for (study, model, domain, layer, phase), row in sources.items():
        if phase != "full":
            continue
        decode = [float(value["peak"]) for (s, m, d, l, p), value in sources.items()
                  if (s, m, d, l) == (study, model, domain, layer) and p.startswith("decode")]
        prefill = sources[study, model, domain, layer, "prefill"]
        full_rows.append(dict(study=study, model=model, **row,
                              typical_decode_peak=median(decode),
                              prefill_peak=prefill["peak"]))
    write(args.output / "fp4_scale_mean_amax_sources.csv", full_rows)


if __name__ == "__main__":
    main()
