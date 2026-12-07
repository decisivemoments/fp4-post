"""Report how much advantage weighting changes the matched-budget channel masks."""

import argparse
import csv
import json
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
    selected_prompts = set(meta["scored_prompt_ids"])
    weights = []
    with (folder / "bf16-rollouts.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            if row["prompt_id"] in selected_prompts and row["reward"] is not None:
                weights.append(abs(row["advantage"]))
    if len(weights) != meta["scored_responses"]:
        raise ValueError(f"Incomplete calibration trace in {folder}")
    squared_weights = sum(value * value for value in weights)
    effective_responses = sum(weights) ** 2 / squared_weights if squared_weights else 0
    return dict(model=folder.name, calibration_problems=meta["questions"],
                generations=meta["generations"], mixed_calibration_groups=meta["sampled_mixed_groups"],
                scored_groups=meta["scored_groups"], mixed_scored_groups=meta["scored_mixed_groups"],
                scored_responses=meta["scored_responses"], effective_weighted_responses=effective_responses,
                advantage_fallback=meta["advantage_fallback"],
                projections=len(rows), budget=meta["budget"],
                projections_changed_vs_unweighted=sum(r["error"] < meta["budget"] for r in rows),
                **{f"mean_shared_channels_with_{key}": mean(row[key] for row in rows)
                   for key in ("peak", "variance", "error")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    rows = [summarize(status.parent) for status in sorted(args.root.glob("*/run.exit"))
            if status.read_text().strip() == "0"]
    if not rows:
        parser.error("No completed calibration jobs")
    with (args.root / "calibration-summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
