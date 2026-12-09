"""Measure sampling uncertainty against text-rule labels on a frozen rollout panel."""

import argparse
import csv
import json
from collections import defaultdict
from itertools import batched
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import rankdata

from rollout_repair_rules import flag_responses, response_signals

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BINS = 20
FEATURES = ("mean_surprisal", "tail_surprisal", "p95_surprisal", "mean_entropy", "tail_entropy")


def read_rows(path):
    with path.open() as handle:
        yield from map(json.loads, handle)


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def summarize_token_stats(row):
    surprisal = -np.asarray(row["sampled_token_logprobs"])
    entropy = np.asarray(row["token_entropy_nats"])
    if row["finish_reason"] == "eos" and len(entropy) > 1:
        surprisal, entropy = surprisal[:-1], entropy[:-1]
    means = (surprisal.mean(), surprisal[-64:].mean(), np.quantile(surprisal, 0.95),
             entropy.mean(), entropy[-64:].mean())
    bins = np.arange(len(entropy)) * BINS // len(entropy)
    sizes = np.bincount(bins, minlength=BINS)
    curves = np.full((2, BINS), np.nan)
    for i, values in enumerate((surprisal, entropy)):
        np.divide(np.bincount(bins, weights=values, minlength=BINS), sizes, out=curves[i], where=sizes > 0)
    return np.asarray(means), curves


def load_panel(root, reference, phase, model, seed, prompts, development):
    count = 8 if phase == "initial" else 4
    relative = Path(phase) / model / f"seed-{seed}"
    filename = relative / "step-0.jsonl"
    old_groups = batched(read_rows(reference / filename), count)
    new_groups = batched(read_rows(root / filename), count)
    result, compared, identical = [], 0, 0
    for prompt, first, new in zip(prompts, old_groups, new_groups, strict=True):
        expected = [(prompt, i) for i in range(count)]
        for group in (first, new):
            if [(row["prompt_id"], row["generation"]) for row in group] != expected:
                raise ValueError(f"Prompt/generation order differs in {filename}")
        compared += count
        identical += sum(a["token_ids"] == b["token_ids"] for a, b in zip(first, new, strict=True))
        single, context = flag_responses([response_signals(row) for row in new])
        # The original repair policy screens retry candidates by the single-response rule.
        flags = context if phase == "initial" else single
        suffix = "development" if prompt in development else "heldout"
        for row, reasons, single_reasons in zip(new, flags, single, strict=True):
            features, curve = summarize_token_stats(row)
            result.append(dict(phase=phase, model=model, seed=seed, prompt_id=prompt,
                               generation=row["generation"], split=suffix, reward=row["reward"],
                               length=row["length"], finish_reason=row["finish_reason"],
                               flagged=bool(reasons), single_flagged=bool(single_reasons),
                               reasons="|".join(reasons), features=features, curve=curve))
    return result, dict(phase=phase, model=model, seed=seed, compared=compared, identical_token_sequences=identical)


def auc(features, flags):
    positives = int(flags.sum())
    negatives = len(flags) - positives
    if not positives or not negatives:
        return np.full(features.shape[1], np.nan)
    rank_sum = rankdata(features, axis=0)[flags].sum(axis=0)
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def group_bootstrap(rows, rng):
    matched = defaultdict(list)
    for row in rows:
        matched[row["prompt_id"], row["seed"]].append(row)
    by_prompt = defaultdict(list)
    for (prompt, _), group in matched.items():
        positives = [row["features"] for row in group if row["flagged"]]
        negatives = [row["features"] for row in group if not row["flagged"]]
        if positives and negatives:
            by_prompt[prompt].append(np.mean(positives, axis=0) - np.mean(negatives, axis=0))
    if not by_prompt:
        empty = np.full(len(FEATURES), np.nan)
        return 0, 0, empty, empty, empty
    sums = np.stack([np.sum(values, axis=0) for values in by_prompt.values()])
    counts = np.asarray([len(values) for values in by_prompt.values()])
    weights = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), size=2000)
    low, high = np.quantile((weights @ sums) / (weights @ counts)[:, None], [0.025, 0.975], axis=0)
    return len(counts), int(counts.sum()), sums.sum(axis=0) / counts.sum(), low, high


def summarize(records, output):
    strata = defaultdict(list)
    for row in records:
        cap = "capped" if row["finish_reason"] == "length" else "not_capped"
        for ending in ("all", cap):
            strata[row["phase"], row["model"], ending, row["split"]].append(row)
    summaries, curves = [], []
    rng = np.random.default_rng(310)
    for phase, model, ending in sorted({key[:3] for key in strata}):
        development = strata[phase, model, ending, "development"]
        direction = np.ones(len(FEATURES))
        if development:
            values = np.stack([row["features"] for row in development])
            direction[auc(values, np.array([row["flagged"] for row in development])) < 0.5] = -1
        for split in ("development", "heldout"):
            rows = strata[phase, model, ending, split]
            if not rows:
                continue
            values = np.stack([row["features"] for row in rows])
            flags = np.array([row["flagged"] for row in rows])
            scores = auc(values * direction, flags)
            n_prompts, n_groups, difference, low, high = group_bootstrap(rows, rng)
            for index, feature in enumerate(FEATURES):
                summaries.append(dict(phase=phase, model=model, ending=ending, split=split, feature=feature,
                                      flagged=int(flags.sum()), unflagged=int((~flags).sum()),
                                      flagged_mean=values[flags, index].mean() if flags.any() else "",
                                      unflagged_mean=values[~flags, index].mean() if (~flags).any() else "",
                                      development_direction=int(direction[index]), auc=scores[index],
                                      matched_prompts=n_prompts, matched_groups=n_groups,
                                      within_group_delta=difference[index], low95=low[index], high95=high[index]))
            if split != "heldout":
                continue
            for flagged in (True, False):
                selected = [row["curve"] for row in rows if row["flagged"] == flagged]
                if not selected:
                    continue
                data = np.stack(selected)
                counts = np.isfinite(data).sum(axis=0)
                averages = np.divide(np.nansum(data, axis=0), counts,
                                     out=np.full((2, BINS), np.nan), where=counts > 0)
                for metric, means, totals in zip(("surprisal", "entropy"), averages, counts, strict=True):
                    for index, (mean, total) in enumerate(zip(means, totals, strict=True)):
                        curves.append(dict(phase=phase, model=model, ending=ending, flagged=flagged, metric=metric,
                                           position_bin=index, relative_position=(index + 0.5) / BINS,
                                           mean=mean, responses=total))
    write_csv(output / "statistics.csv", summaries)
    write_csv(output / "position-curves.csv", curves)
    for ending in ("all", "capped", "not_capped"):
        panels = [(model, metric) for model in sorted({row["model"] for row in records})
                  for metric in ("surprisal", "entropy")]
        fig, axes = plt.subplots(len(panels) // 2, 2, figsize=(10, 3.2 * len(panels) // 2), squeeze=False)
        for axis, (model, metric) in zip(axes.flat, panels, strict=True):
            for flagged, label in ((True, "Rule-flagged"), (False, "Unflagged")):
                subset = [row for row in curves if row["phase"] == "initial" and row["ending"] == ending
                          and row["model"] == model and row["metric"] == metric and row["flagged"] == flagged]
                if subset:
                    axis.plot([row["relative_position"] for row in subset], [row["mean"] for row in subset], label=label)
            axis.set(title=model, xlabel="Relative response position", ylabel=f"{metric.capitalize()} (nats)")
            if axis.lines:
                axis.legend()
        fig.tight_layout()
        fig.savefig(output / f"heldout-initial-{ending}.png", dpi=160)
        plt.close(fig)


def summarize_reasons(records, output):
    strata = defaultdict(list)
    for row in records:
        if row["phase"] == "initial" and row["split"] == "heldout":
            ending = "capped" if row["finish_reason"] == "length" else "not_capped"
            strata[row["model"], ending].append(row)
    result = []
    rng = np.random.default_rng(310)
    for (model, ending), rows in sorted(strata.items()):
        by_reason = defaultdict(list)
        unflagged = []
        for row in rows:
            if row["flagged"]:
                for reason in row["reasons"].split("|"):
                    by_reason[reason].append(row)
            else:
                unflagged.append(row)
        for reason, flagged in sorted(by_reason.items()):
            matched_prompts, matched_groups, differences, low, high = group_bootstrap(
                [*unflagged, *flagged], rng
            )
            for i, feature in enumerate(FEATURES):
                result.append(dict(model=model, ending=ending, reason=reason, feature=feature,
                                   flagged=len(flagged), matched_prompts=matched_prompts, matched_groups=matched_groups,
                                   delta_nats=differences[i], low95=low[i], high95=high[i]))
    write_csv(output / "rule-reason-paired.csv", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path, help="Original response repair experiment with token IDs")
    args = parser.parse_args()
    prompts = json.loads((args.root / "prompts.json").read_text())
    development = set(json.loads((args.root / "development.json").read_text()))
    development.update(json.loads((args.root / "inspected-prompts.json").read_text()))
    records, identity = [], []
    models = ("qwen2.5-0p5", "qwen2.5-math-1p5")
    for phase, seeds in (("initial", (42, 43, 44)), ("retry", (1042, 1043, 1044))):
        for model in models:
            for seed in seeds:
                rows, comparison = load_panel(args.root, args.reference, phase, model, seed, prompts, development)
                records.extend(rows)
                identity.append(comparison)
                print(f"Read {phase}/{model}/{seed}: {len(rows)} answers", flush=True)
    output = args.root / "probability-analysis"
    output.mkdir(exist_ok=True)
    write_csv(output / "original-token-identity.csv", identity)
    write_csv(output / "response-features.csv", [
        {**{key: value for key, value in row.items() if key not in ("features", "curve")},
         **dict(zip(FEATURES, row["features"], strict=True))} for row in records
    ])
    summarize(records, output)
    summarize_reasons(records, output)
    print(f"Analyzed {len(records)} answers in {output}")


if __name__ == "__main__":
    main()
