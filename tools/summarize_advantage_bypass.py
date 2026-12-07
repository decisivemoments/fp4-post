"""Report how much advantage weighting changes the matched-budget channel masks."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import torch


def summarize(folder):
    saved = torch.load(folder / "profiles.pt", weights_only=True, map_location="cpu")
    meta = saved["metadata"]
    rows = []
    for profile in saved["profiles"].values():
        selections = {key: set(value.tolist()) for key, value in profile["channel_sets"].items()}
        selections["peak"] = set(profile["peak_channels"].tolist())
        if not all(len(channels) == meta["budget"] for channels in selections.values()):
            raise ValueError(f"Invalid bypass budget in {folder}")
        advantage = selections["advantage"]
        rows.append({key: len(advantage & selections[key]) for key in ("peak", "variance", "error")})
    if meta["advantage_fallback"] and any(r["error"] != meta["budget"] for r in rows):
        raise ValueError(f"Fallback should match the unweighted masks in {folder}")
    return dict(model=folder.name, calibration_problems=meta["questions"],
                generations=meta["generations"], mixed_calibration_groups=meta["sampled_mixed_groups"],
                scored_groups=meta["scored_groups"], mixed_scored_groups=meta["scored_mixed_groups"],
                scored_responses=meta["scored_responses"], advantage_fallback=meta["advantage_fallback"],
                projections=len(rows), budget=meta["budget"],
                projections_changed_vs_unweighted=sum(r["error"] < meta["budget"] for r in rows),
                **{f"mean_shared_channels_with_{key}": mean(row[key] for row in rows)
                   for key in ("peak", "variance", "error")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    rows = [summarize(path.parent) for path in sorted(args.root.glob("*/profiles.pt"))
            if (path.parent / "run.exit").read_text().strip() == "0"]
    if not rows:
        parser.error("No completed calibration jobs")
    with (args.root / "calibration-summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
