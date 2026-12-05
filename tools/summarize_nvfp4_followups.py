"""Verify and summarize the NVFP4 fixed-scale follow-up results."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median


def read(path, model):
    with path.open(newline="") as handle:
        return [dict(model=model, **row) for row in csv.DictReader(handle)]


def save(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    models = sorted(args.runs.joinpath("mean").iterdir())
    logprobs, recon, bypass, frozen, zeros = [], {}, [], [], []
    for model in models:
        name = model.name
        for backend in ("native", "qdq"):
            folder = model / backend
            metadata = json.loads((folder / "completed.json").read_text())
            results = read(folder / "logprobs.csv", name)
            assert len(results) == 3 * len(metadata["modes"])
            logprobs.extend(results)
            for row in read(folder / "reconstruction.csv", name):
                pair = (name, row["domain"], row["layer"], row["phase"], backend)
                recon[pair, row["mode"]] = row
        directory = args.runs / "bypass" / name
        data = read(directory / "logprobs.csv", name)
        assert len(data) == 9 and all("decode_bf16_mae" in row for row in data)
        assert all(float(row["mismatch_max"]) == 0 for row in data if row["mode"] == "rowwise_fp32")
        bypass.extend(data)
        frozen.extend(read(directory / "frozen-inputs.csv", name))
        zeros.extend(read(args.runs / "zeros" / name / "zero-stages.csv", name))

    reconstruction = defaultdict(list)
    for (pair, mode), row in recon.items():
        _, _, _, phase, backend = pair
        phase_family = "decode" if phase.startswith("decode") else phase
        reference = float(recon[pair, "fixed"]["relative_l2"])
        pre = float(recon[pair, "fixed_fp32_pre_local_mean"]["relative_l2"])
        relative = float(row["relative_l2"])
        reconstruction[backend, phase_family, mode].append(
            (relative, relative / reference, abs(relative - pre), float(row["quantization_nonzero_to_zero_fraction"]))
        )
    summary = []
    for (backend, phase, mode), values in sorted(reconstruction.items()):
        local, ratios, differences, erased = zip(*values)
        summary.append(dict(backend=backend, phase=phase, mode=mode, pairs=len(values),
                            median_relative_l2=median(local), median_ratio_to_fixed=median(ratios),
                            median_absolute_l2_difference_from_fp32_pre_local=median(differences),
                            max_absolute_l2_difference_from_fp32_pre_local=max(differences),
                            median_nonzero_to_zero_fraction=median(erased)))
    for suffix, rows in (("logprobs", logprobs), ("reconstruction", summary),
                         ("bypass", bypass), ("bypass_frozen", frozen), ("zero_stages", zeros)):
        save(args.output / f"fp4_followup_{suffix}.csv", rows)


if __name__ == "__main__":
    main()
