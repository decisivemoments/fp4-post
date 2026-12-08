"""Summarize short Native FP4 runs from their logs and token traces."""

import argparse
import ast
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, quantiles
from tempfile import NamedTemporaryFile


def jsonl_rows(path):
    with path.open(encoding="utf-8", newline="\n") as handle:
        for line in handle:
            if line.endswith("\n"):
                yield json.loads(line)


def summarize(root):
    rewards, mismatch = [], []
    for model in sorted(root.glob("qwen*")):
        for mode in ("direct", "fixed", "fixed_mean_bias16", "dynamic_local_mean_16"):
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
                for row in jsonl_rows(file):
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
        for row in jsonl_rows(file):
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


def summarize_downstream(root, directory="downstream"):
    results = []
    for marker in sorted((root / directory).glob("*/*/step-*/complete")):
        attempt = Path(marker.read_text().strip())
        with (attempt / "accuracy.csv").open(newline="") as handle:
            for row in csv.DictReader(handle):
                results.append(dict(model=marker.parents[2].name, mode=marker.parents[1].name,
                                    optimizer_step=marker.parent.name.removeprefix("step-"), **row))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--accuracy-only", action="store_true")
    args = parser.parse_args()
    files = ("heldout-summary.csv", "downstream-summary.csv", "downstream-bf16-summary.csv")
    results = (summarize_heldout(args.root), summarize_downstream(args.root),
               summarize_downstream(args.root, "downstream-bf16"))
    if not args.accuracy_only:
        files = ("reward-summary.csv", "same-weight-tim-summary.csv", *files)
        results = (*summarize(args.root), *results)
    for filename, rows in zip(files, results, strict=True):
        if rows:
            with NamedTemporaryFile(mode="w", newline="", dir=args.root, delete=False) as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            temporary = Path(f.name)
            target = args.root / filename
            temporary.chmod(target.stat().st_mode & 0o777 if target.exists() else 0o644)
            temporary.replace(target)


if __name__ == "__main__":
    main()
