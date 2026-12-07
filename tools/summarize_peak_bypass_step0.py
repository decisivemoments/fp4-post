"""Summarize the paired step-zero rollout and same-weight TIM panel."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, quantiles

from summarize_native_fixed_grpo import jsonl_rows


def summarize(folder, expected_prompts, generations):
    rows = {(r["prompt_id"], r["generation"]): r for r in jsonl_rows(folder / "step-0.jsonl")}
    groups = defaultdict(list)
    for (prompt_id, _), row in rows.items():
        groups[prompt_id].append(row["reward"])
    expected_keys = {(prompt_id, sample) for prompt_id in groups for sample in range(generations)}
    if len(groups) != expected_prompts or rows.keys() != expected_keys:
        raise ValueError(f"Incomplete sample groups in {folder}")

    tim = {"train_raw": [], "position_aligned_raw": []}
    seen = set()
    for row in jsonl_rows(folder / "same-weight-logprobs-rank0.jsonl"):
        key = row["prompt_id"], row["generation"]
        if key in seen or rows[key]["length"] != len(row["rollout_raw"]):
            raise ValueError(f"Unpaired TIM sequence {key} in {folder}")
        seen.add(key)
        for name, values in tim.items():
            values.extend(abs(a - b) for a, b in zip(row["rollout_raw"], row[name], strict=True))
    if seen != expected_keys:
        raise ValueError(f"Incomplete TIM trace in {folder}")
    batches = list(jsonl_rows(folder / "step-0.batches.jsonl"))
    tokens = sum(row["length"] for row in rows.values())
    if tokens != sum(batch["generated_tokens"] for batch in batches) or tokens != len(tim["train_raw"]):
        raise ValueError(f"Token counts disagree in {folder}")
    duration = sum(batch["rollout_seconds"] for batch in batches)
    result = dict(
        model=folder.parent.name, mode=folder.name, prompts=len(groups), completions=len(rows),
        accuracy=mean(row["reward"] for row in rows.values()),
        effective_groups=mean(min(group) != max(group) for group in groups.values()),
        tokens=tokens, mean_length=tokens / len(rows),
        terminated_fraction=mean(row["terminated"] for row in rows.values()),
        rollout_seconds=duration, rollout_tokens_per_second=tokens / duration,
    )
    for prefix, values in zip(("tim", "position_aligned_tim"), tim.values(), strict=True):
        p = quantiles(values, n=100, method="inclusive") if len(values) > 1 else values * 99
        result.update({f"{prefix}_p50": p[49], f"{prefix}_p95": p[94], f"{prefix}_p99": p[98],
                       f"{prefix}_max": max(values), f"{prefix}_exact_tokens": values.count(0)})
    return result, expected_keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--generations", type=int, default=4)
    args = parser.parse_args()
    results = []
    for model in sorted(args.root.glob("qwen*")):
        prompt_keys = None
        for mode in ("direct", "fixed", "fixed_mean_bias16", "fixed_peak_bypass16", "fixed_variance_bypass16",
                     "fixed_error_bypass16", "fixed_advantage_bypass16", "dynamic_peak_bypass16"):
            folder = model / mode
            status = folder / "run.exit"
            if not status.is_file() or status.read_text().strip() != "0":
                continue
            row, keys = summarize(folder, args.count, args.generations)
            if prompt_keys is not None and keys != prompt_keys:
                raise ValueError(f"Modes did not evaluate the same questions in {model}")
            prompt_keys = keys
            results.append(row)
    if not results:
        raise ValueError(f"No completed runs in {args.root}")
    with (args.root / "step0-summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
