"""Summarize short Native FP4 runs from their logs and token traces."""

import argparse
import ast
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, quantiles


def summarize(root):
    rewards, mismatch = [], []
    for model in sorted(root.glob("qwen*")):
        for mode in ("direct", "fixed", "fixed_mean_bias16"):
            log = root / f"{model.name}-{mode}.log"
            if not log.is_file():
                continue
            logs = log.read_text(errors="replace")
            steps = [ast.literal_eval(line) for line in re.findall(r"\{'loss': [^\n\r]+\}", logs)]
            if steps:
                reward = [row["reward"] for row in steps]
                rewards.append(dict(
                    model=model.name, mode=mode, steps=len(steps), first_reward=reward[0],
                    max_reward=max(reward), first5_mean=mean(reward[:5]) if len(reward) >= 5 else "",
                    last5_mean=mean(reward[-5:]) if len(reward) >= 5 else "",
                    last5_effective_groups=(mean(1 - r["frac_reward_zero_std"] for r in steps[-5:])
                                            if len(reward) >= 5 else ""),
                    mean_step_seconds=mean(r["step_time"] for r in steps), complete="Training completed." in logs,
                ))

            tokens, aligned_tokens = defaultdict(list), defaultdict(list)
            for file in (model / mode).glob("same-weight-logprobs-rank*.jsonl"):
                for line in file.read_text().splitlines(keepends=True):
                    if not line.endswith("\n"):
                        continue
                    row = json.loads(line)
                    tokens[row["optimizer_step"]].extend(
                        abs(a - b) for a, b in zip(row["rollout_raw"], row["train_raw"], strict=True)
                    )
                    if "position_aligned_raw" in row:
                        aligned_tokens[row["optimizer_step"]].extend(
                            abs(a - b) for a, b in zip(row["rollout_raw"], row["position_aligned_raw"], strict=True)
                        )
            for step, delta in sorted(tokens.items()):
                percentiles = quantiles(delta, n=100, method="inclusive") if len(delta) > 1 else delta * 99
                aligned = aligned_tokens[step]
                if len(aligned) > 1:
                    aligned_percentiles = quantiles(aligned, n=100, method="inclusive")
                else:
                    aligned_percentiles = (aligned or [""]) * 99
                mismatch.append(dict(model=model.name, mode=mode, optimizer_step=step, tokens=len(delta),
                                     exact_tokens=delta.count(0), mismatch_p50=percentiles[49],
                                     mismatch_p95=percentiles[94], mismatch_p99=percentiles[98],
                                     mismatch_max=max(delta), position_aligned_tokens=len(aligned),
                                     position_aligned_p95=aligned_percentiles[94],
                                     position_aligned_p99=aligned_percentiles[98]))
    return rewards, mismatch


def summarize_heldout(root):
    results = []
    for file in sorted((root / "heldout").glob("*/*/step-*.jsonl")):
        groups = defaultdict(list)
        lengths, terminated = [], []
        for line in file.read_text().splitlines(keepends=True):
            if not line.endswith("\n"):
                continue
            row = json.loads(line)
            groups[row["prompt_id"]].append(float(row["reward"] or 0))
            lengths.append(row["length"])
            terminated.append(row["terminated"])
        if groups:
            results.append(dict(
                model=file.parent.parent.name, mode=file.parent.name, optimizer_step=file.stem.split("-")[-1],
                prompts=len(groups), completions=len(lengths), accuracy=mean(mean(group) for group in groups.values()),
                effective_groups=mean(min(group) != max(group) for group in groups.values()),
                mean_length=mean(lengths), terminated_fraction=mean(terminated),
            ))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    files = ("reward-summary.csv", "same-weight-tim-summary.csv", "heldout-summary.csv")
    results = (*summarize(args.root), summarize_heldout(args.root))
    for filename, rows in zip(files, results, strict=True):
        if rows:
            with (args.root / filename).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main()
