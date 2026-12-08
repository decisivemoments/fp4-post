"""Measure the value of a loop flag for same-prompt resampling across rollout seeds."""

import argparse
import csv
import json
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np

from rollout_quality import QualityConfig, _simple_tokenize
from summarize_native_fixed_grpo import jsonl_rows


def loop_position(text, threshold):
    tokens = _simple_tokenize(text)
    before = 0
    for _, run in groupby(tokens):
        count = sum(1 for _ in run)
        if count > threshold:
            return (before + threshold + 1) / len(tokens)
        before += count
    return None


def load_groups(folder, prompt_ids):
    rows = defaultdict(dict)
    for row in jsonl_rows(folder / "step-0.jsonl"):
        prompt, generation = row["prompt_id"], row["generation"]
        if generation in rows[prompt] or row["reward"] not in (0, 1):
            raise ValueError(f"Unexpected sample in {folder}: {prompt}/{generation}")
        rows[prompt][generation] = row
    if rows.keys() != set(prompt_ids) or any(set(group) != set(range(4)) for group in rows.values()):
        raise ValueError(f"Incomplete rollout groups in {folder}")
    return [[rows[prompt][i] for i in range(4)] for prompt in prompt_ids]


def collect(root, prompt_ids):
    threshold = QualityConfig().max_token_run_thresh
    records = defaultdict(list)
    modes = []
    for model in sorted((root / "rollout").glob("qwen*")):
        by_mode = defaultdict(dict)
        for status in sorted(model.glob("seed-*/*/run.exit")):
            if status.read_text().strip() == "0":
                by_mode[status.parent.name][int(status.parent.parent.name.removeprefix("seed-"))] = status.parent
        for mode, folders in sorted(by_mode.items()):
            # Use all three fixed seed pairs or none, so partial modes do not enter the audit.
            if folders.keys() != {42, 43, 44}:
                continue
            groups = {seed: load_groups(folder, prompt_ids) for seed, folder in folders.items()}
            for source, retry in ((42, 43), (43, 44), (44, 42)):
                for index, (initial, future) in enumerate(zip(groups[source], groups[retry], strict=True)):
                    if any(row["reward"] for row in initial):
                        continue
                    positions = [loop_position(row["text"], threshold) for row in initial]
                    count = sum(pos is not None for pos in positions)
                    early = any(pos is not None and pos <= 0.5 for pos in positions)
                    records[model.name, mode, source].append(
                        (index, count, early, future[0]["reward"], any(row["reward"] for row in future))
                    )
            modes.append((model.name, mode))
        included = ", ".join(mode for tag, mode in modes if tag == model.name)
        print(f"Scanned {model.name}: {included or 'no three-seed modes'}", flush=True)
    return records, modes


def effects(strata, n_prompts, bootstrap):
    strata = [np.asarray(rows, dtype=np.int64) for rows in strata if rows]
    for rule, flag in (
        ("any_loop", lambda row: row[:, 1] >= 1),
        ("two_or_more_loops", lambda row: row[:, 1] >= 2),
        ("loop_by_lexical_midpoint", lambda row: row[:, 2] == 1),
    ):
        for metric, column in (("first_retry", 3), ("any_of_four_retries", 4)):
            totals = np.zeros((4, n_prompts), dtype=int)
            compared = []
            for row in strata:
                selected = flag(row)
                counts = np.zeros_like(totals)
                for selected_rows, offset in ((selected, 0), (~selected, 2)):
                    ids = row[selected_rows, 0]
                    counts[offset, ids] = 1
                    counts[offset + 1, ids] = row[selected_rows, column]
                totals += counts
                if selected.any() and (~selected).any():
                    compared.append(counts)
            yes, y_success, no, n_success = totals.sum(axis=1)
            if not compared:
                continue
            comparisons = np.stack(compared)
            # Compare each flagged group to the unflagged rate within its model/mode/seed.
            # Resample prompt IDs jointly because the same prompts recur across strata.
            weights = bootstrap
            delta = []
            for start in range(0, len(weights), 256):
                y, ys, n, ns = (comparisons @ weights[start:start + 256].T).transpose(1, 0, 2)
                paired = (y > 0) & (n > 0)
                expected = np.divide(ns * y, n, out=np.zeros_like(ys, dtype=float), where=paired)
                denominator = np.where(paired, y, 0).sum(axis=0)
                shifts = np.divide((np.where(paired, ys, 0) - expected).sum(axis=0), denominator,
                                   out=np.full(len(denominator), np.nan), where=denominator > 0)
                delta.extend(shifts)
            matched_yes, matched_success, matched_no, matched_no_success = comparisons.sum(axis=2).T
            matched_total = matched_yes.sum()
            expected_success = (matched_yes * matched_no_success / matched_no).sum()
            low, high = np.nanquantile(delta, [0.025, 0.975])
            yield dict(rule=rule, metric=metric, flagged=int(yes), flagged_correct=int(y_success),
                       unflagged=int(no), unflagged_correct=int(n_success),
                       matched_flagged=int(matched_total), matched_strata=len(compared),
                       adjusted_delta_pp=100 * (matched_success.sum() - expected_success) / matched_total,
                       ci95_low_pp=100 * low, ci95_high_pp=100 * high)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prompt_ids = json.loads((args.root / "prompts.json").read_text())
    records, modes = collect(args.root, prompt_ids)
    if not modes:
        raise ValueError("No model/mode has all three completed seeds")
    bootstrap = np.random.default_rng(127).multinomial(
        len(prompt_ids), np.full(len(prompt_ids), 1 / len(prompt_ids)), size=10_000
    )
    output = [dict(model="all", **row) for row in effects(records.values(), len(prompt_ids), bootstrap)]
    for model in sorted({tag for tag, _ in modes}):
        output += [dict(model=model, **row) for row in effects(
            [value for key, value in records.items() if key[0] == model], len(prompt_ids), bootstrap
        )]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=output[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    print(f"{len(modes)} complete model/mode panels; {len(output)} estimates", flush=True)


if __name__ == "__main__":
    main()
