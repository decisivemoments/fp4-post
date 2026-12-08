"""Validate and summarize the multi-seed held-out channel ranking experiment."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from summarize_native_fixed_grpo import jsonl_rows


MODE_NAMES = (
    "fixed", "fixed_variance_bypass16", "fixed_residual_l2_bypass16", "fixed_error_bypass16",
)
PANEL_MODELS = {"qwen2.5-0p5", "qwen2.5-math-1p5", "qwen2.5-math-7b", "qwen3-0p6", "qwen3-1p7", "qwen3-4b"}


def read_run(folder, prompt_ids):
    rows = list(jsonl_rows(folder / "step-0.jsonl"))
    expected = [(prompt, generation) for prompt in prompt_ids for generation in range(4)]
    keys = [(row["prompt_id"], row["generation"]) for row in rows]
    if keys != expected or any(row["reward"] not in (0, 1) for row in rows):
        raise ValueError(f"Unexpected prompt order, sample index or reward in {folder}")
    rewards = np.asarray([row["reward"] for row in rows]).reshape(-1, 4)
    batches = list(jsonl_rows(folder / "step-0.batches.jsonl"))
    lengths = [row["length"] for row in rows]
    tokens = sum(lengths)
    if (tokens != sum(batch["generated_tokens"] for batch in batches)
            or len(prompt_ids) != sum(batch["prompts"] for batch in batches)):
        raise ValueError(f"Rollout and timing totals disagree in {folder}")
    seconds = sum(batch["rollout_seconds"] for batch in batches)
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"Invalid rollout duration in {folder}")
    rng = [line.partition("=")[2] for line in (folder / "run.log").read_text().splitlines()
           if line.startswith("Sampling CUDA RNG sha256=")]
    if len(rng) != 1:
        raise ValueError(f"Missing or duplicate initial sampling RNG digest in {folder}")
    mixed = rewards.min(axis=1) != rewards.max(axis=1)
    return dict(prompts=len(prompt_ids), completions=len(rows), correct=int(rewards.sum()),
                effective_groups=int(mixed.sum()), all_wrong_groups=int((rewards.max(axis=1) == 0).sum()),
                terminated=sum(row["terminated"] for row in rows), tokens=tokens, rollout_seconds=seconds), \
        np.stack([rewards.mean(axis=1), mixed]), rng[0]


def save_csv(path, rows):
    if rows:
        with path.with_suffix(".tmp").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        path.with_suffix(".tmp").replace(path)


def with_rates(totals):
    return {**totals, "accuracy": totals["correct"] / totals["completions"],
            "effective_group_rate": totals["effective_groups"] / totals["prompts"],
            "termination_rate": totals["terminated"] / totals["completions"],
            "rollout_tokens_per_second": totals["tokens"] / totals["rollout_seconds"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--publish", type=Path, help="Write compact CSVs here only after the full panel passes validation.")
    args = parser.parse_args()
    prompts = json.loads((args.root / "prompts.json").read_text())
    per_seed, pooled, contrasts = [], [], []
    bootstrap = np.random.default_rng(127).integers(0, len(prompts), size=(10_000, len(prompts)))
    for model in sorted((args.root / "rollout").glob("qwen*")):
        by_mode = {mode: {} for mode in MODE_NAMES}
        for seed in args.seeds:
            digests = set()
            for mode in MODE_NAMES:
                folder = model / f"seed-{seed}" / mode
                exit_path = folder / "run.exit"
                if not exit_path.is_file() or exit_path.read_text().strip() != "0":
                    continue
                totals, values, digest = read_run(folder, prompts)
                digests.add(digest)
                by_mode[mode][seed] = totals, values
                per_seed.append(dict(model=model.name, mode=mode, seed=seed, **with_rates(totals)))
            if len(digests) > 1:
                raise ValueError(f"Sampling RNG initialization diverged for {model.name}, seed {seed}")

        for mode, runs in by_mode.items():
            if len(runs) != len(args.seeds):
                continue
            totals = {key: sum(run[0][key] for run in runs.values()) for key in next(iter(runs.values()))[0]}
            pooled.append(dict(model=model.name, mode=mode, seeds=len(runs), unique_prompts=len(prompts),
                               **with_rates(totals)))

        gradient = by_mode["fixed_error_bypass16"]
        for reference in MODE_NAMES[:-1]:
            baseline = by_mode[reference]
            if len(gradient) != len(args.seeds) or len(baseline) != len(args.seeds):
                continue
            # Repeated seeds share prompts. Average seeds within prompt before resampling prompts.
            diffs = np.stack([gradient[seed][1] - baseline[seed][1] for seed in args.seeds])
            averaged = diffs.mean(axis=0)
            for metric, delta, by_seed in zip(("accuracy", "effective_group_rate"), averaged,
                                              diffs.mean(axis=2).T, strict=True):
                low, high = np.quantile(delta[bootstrap].mean(axis=1), [0.025, 0.975])
                contrasts.append(dict(model=model.name, reference=reference, metric=metric,
                                      delta_pp=delta.mean() * 100, ci95_low_pp=low * 100,
                                      ci95_high_pp=high * 100,
                                      seed_deltas_pp=" ".join(f"{seed}:{value * 100:+.4f}"
                                                             for seed, value in zip(args.seeds, by_seed))))
    save_csv(args.root / "per-seed.csv", per_seed)
    save_csv(args.root / "summary.csv", pooled)
    save_csv(args.root / "paired.csv", contrasts)
    print(f"{len(per_seed)} seed/mode runs, {len(pooled)} completed model/mode rows, {len(contrasts)} contrasts")
    if args.publish is not None:
        expected = {(model, mode) for model in PANEL_MODELS for mode in MODE_NAMES}
        if {(row["model"], row["mode"]) for row in pooled} != expected:
            raise ValueError("Publication requires the complete six-model panel")
        save_csv(args.publish / "native_bypass_ranking_step0.csv", pooled)
        save_csv(args.publish / "native_bypass_ranking_step0_paired.csv", contrasts)


if __name__ == "__main__":
    main()
