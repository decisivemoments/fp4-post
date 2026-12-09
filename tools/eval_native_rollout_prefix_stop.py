"""Replay causal entropy stops against frozen FP4 completions and their final labels."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from analyze_native_rollout_probabilities import read_rows, write_csv


CHECKS = (256, 384, 512)
WINDOW = 64
LABELS = {
    "garbled": {"mixed_script_tail", "garbled"},
    "loop": {"token_loop", "tail_loop", "repeated_line"},
}
DETECTORS = {"high_entropy": "garbled", "low_entropy": "loop", "low_entropy_repeat": "loop", "repeat_only": "loop"}
SCHEDULES = {"at_512": (-1,), "up_to_512": (0, 1, 2)}


def repeats_at_end(prefix):
    if len(prefix) >= 12 and len(set(prefix[-12:])) == 1:
        return True
    return any(len(prefix) >= 4 * width and prefix[-4 * width:] == prefix[-width:] * 4
               for width in range(2, 33))


def prefix_features(row):
    length = row["length"]
    entropy = row["token_entropy_nats"]
    ids = row["token_ids"]
    if len(ids) != length or len(entropy) != length:
        raise ValueError("Saved entropy and tokens must match the completion length")
    means = np.full(len(CHECKS), np.nan)
    repeats = np.zeros(len(CHECKS), dtype=bool)
    for i, checkpoint in enumerate(CHECKS):
        # At the decision point this row must still be live. No later token is read.
        if length > checkpoint:
            means[i] = np.mean(entropy[checkpoint - WINDOW:checkpoint])
            repeats[i] = repeats_at_end(ids[:checkpoint])
    return means, repeats


def load_records(root):
    labels_path = root / "probability-analysis/response-features.csv"
    with labels_path.open() as handle:
        labels = {}
        for row in csv.DictReader(handle):
            key = row["phase"], row["model"], int(row["seed"]), int(row["prompt_id"]), int(row["generation"])
            row["reasons"] = set(row["reasons"].split("|")) if row["reasons"] else set()
            labels[key] = row
    records = defaultdict(list)
    for phase in ("initial", "retry"):
        for filename in sorted((root / phase).glob("*/seed-*/step-0.jsonl")):
            model = filename.parent.parent.name
            seed = int(filename.parent.name.removeprefix("seed-"))
            if (filename.parent / "run.exit").read_text().strip() != "0":
                raise ValueError(f"Incomplete probability panel: {filename}")
            for row in read_rows(filename):
                key = phase, model, seed, row["prompt_id"], row["generation"]
                label = labels.pop(key)
                if int(label["length"]) != row["length"] or float(label["reward"]) != row["reward"]:
                    raise ValueError(f"Mismatched probability/label records: {key}")
                means, repeats = prefix_features(row)
                records[phase, model, label["split"]].append(dict(
                    seed=seed, prompt=row["prompt_id"], generation=row["generation"], reward=bool(row["reward"]),
                    length=row["length"], reasons=label["reasons"], means=means, repeats=repeats,
                ))
    if labels or sum(map(len, records.values())) != 18432:
        raise ValueError("Expected all 18,432 completions to match their labels")
    return records


def policy_data(records, detector, schedule):
    steps = list(SCHEDULES[schedule])
    entropy = np.stack([row["means"] for row in records])[:, steps]
    live = np.isfinite(entropy)
    score = entropy if detector == "high_entropy" else -entropy
    ready = live.copy()
    if detector in ("low_entropy_repeat", "repeat_only"):
        ready &= np.stack([row["repeats"] for row in records])[:, steps]
    if detector == "repeat_only":
        score = np.zeros_like(entropy)
    score = np.where(ready, score, -np.inf)
    positive = np.array([not LABELS[DETECTORS[detector]].isdisjoint(row["reasons"]) for row in records])
    clean = np.array([not row["reasons"] for row in records])
    correct = np.array([row["reward"] for row in records])
    return np.array(CHECKS)[steps], score, live.any(axis=1), positive, clean, correct


def fit_threshold(data, max_unflagged_rate):
    _, score, live, positive, clean, correct = data
    best = score.max(axis=1)
    # Candidate thresholds need only be considered at observed scores. A tie
    # enters as a block, so the fitted policy exactly matches the replay policy.
    order = np.argsort(-best, kind="stable")
    order = order[np.isfinite(best[order])]
    if not len(order):
        return np.inf
    last = np.r_[np.flatnonzero(np.diff(best[order]) != 0), len(order) - 1]
    true_hits = np.cumsum(positive[order])[last]
    unflagged_cuts = np.cumsum(clean[order])[last]
    correct_cuts = np.cumsum(correct[order])[last]
    allowed = (correct_cuts == 0) & (unflagged_cuts <= max_unflagged_rate * (clean & live).sum())
    eligible = np.flatnonzero(allowed & (true_hits > 0))
    if not len(eligible):
        return np.inf
    # Descending threshold order breaks ties in favor of fewer cuts.
    return best[order[last[eligible[np.argmax(true_hits[eligible])]]]]


def replay(data, threshold):
    steps, score, *_ = data
    crossed = score >= threshold
    return np.where(crossed.any(axis=1), steps[crossed.argmax(axis=1)], 0)


def cut_correct_groups(records, stopped):
    correct_by_group = Counter((row["prompt"], row["seed"]) for row in records if row["reward"])
    cut_by_group = Counter((row["prompt"], row["seed"]) for row, stop in zip(records, stopped, strict=True)
                           if row["reward"] and stop)
    return sum(count == correct_by_group[group] for group, count in cut_by_group.items())


def metrics(records, data, stops):
    _, _, live, positive, clean, correct = data
    cut = stops > 0
    hit = cut & positive
    length = np.array([row["length"] for row in records])
    savings = length - stops
    result = dict(
        responses=len(records), eligible=int(live.sum()), target_total=int(positive.sum()),
        target_eligible=int((live & positive).sum()), cuts=int(cut.sum()), target_hits=int(hit.sum()),
        other_rule_cuts=int((cut & ~positive & ~clean).sum()), unflagged_cuts=int((cut & clean).sum()),
        unflagged_eligible=int((clean & live).sum()), correct_cuts=int((cut & correct).sum()),
        correct_total=int(correct.sum()), correct_eligible=int((correct & live).sum()),
        groups_losing_every_correct=cut_correct_groups(records, cut),
        target_precision=float(hit.sum() / cut.sum()) if cut.any() else "",
        eligible_recall=float(hit.sum() / (live & positive).sum()) if (live & positive).any() else "",
        total_recall=float(hit.sum() / positive.sum()) if positive.any() else "",
        median_target_stop=int(np.median(stops[hit])) if hit.any() else "",
        median_target_tokens_early=float(np.median(savings[hit])) if hit.any() else "",
        target_tokens_saved=int(savings[hit].sum()), total_tokens_skipped=int(savings[cut].sum()),
        panel_tokens=int(length.sum()),
    )
    return result, cut


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-unflagged-rate", type=float, default=0.01,
                        help="Development false-stop ceiling among still-live unflagged responses")
    args = parser.parse_args()
    if not 0 <= args.max_unflagged_rate <= 1:
        parser.error("--max-unflagged-rate must be between zero and one")
    records = load_records(args.root)
    results, details, reason_counts = [], [], []
    thresholds = {}
    for model in sorted({key[1] for key in records}):
        for schedule in SCHEDULES:
            for detector, family in DETECTORS.items():
                development = records["initial", model, "development"]
                threshold = 0.0 if detector == "repeat_only" else fit_threshold(
                    policy_data(development, detector, schedule), args.max_unflagged_rate
                )
                thresholds[model, detector, schedule] = threshold
                for phase, split in (("initial", "development"), ("initial", "heldout"), ("retry", "heldout")):
                    panel = records[phase, model, split]
                    data = policy_data(panel, detector, schedule)
                    stops = replay(data, threshold)
                    result, cut = metrics(panel, data, stops)
                    keys = dict(model=model, phase=phase, split=split, schedule=schedule, detector=detector)
                    entropy_threshold = (threshold if detector == "high_entropy" else -threshold
                                         ) if np.isfinite(threshold) else "disabled"
                    if detector == "repeat_only":
                        entropy_threshold = "not_used"
                    results.append(dict(**keys, family=family, entropy_threshold=entropy_threshold, **result))
                    if split == "heldout":
                        for row, stop in zip(panel, stops, strict=True):
                            if stop:
                                details.append(dict(**keys, seed=row["seed"], prompt_id=row["prompt"],
                                                    generation=row["generation"], stop_token=stop,
                                                    original_length=row["length"], correct=row["reward"],
                                                    reasons="|".join(sorted(row["reasons"]))))
                        for reason in sorted(LABELS[family]):
                            matches = np.array([reason in row["reasons"] for row in panel])
                            reason_counts.append(dict(**keys, reason=reason, target_total=int(matches.sum()),
                                                      target_eligible=int((matches & data[2]).sum()),
                                                      target_hits=int((matches & cut).sum())))
    combined = []
    for (phase, model, split), panel in sorted(records.items()):
        if split != "heldout":
            continue
        for schedule in SCHEDULES:
            for low in ("low_entropy", "low_entropy_repeat"):
                active = ("high_entropy", low)
                data = [policy_data(panel, detector, schedule) for detector in active]
                both = [replay(inputs, thresholds[model, detector, schedule])
                        for inputs, detector in zip(data, active, strict=True)]
                cut = (both[0] > 0) | (both[1] > 0)
                stops = np.minimum(np.where(both[0] > 0, both[0], np.inf),
                                   np.where(both[1] > 0, both[1], np.inf))
                merged = (data[0][0], None, data[0][2], data[0][3] | data[1][3], data[0][4], data[0][5])
                result, _ = metrics(panel, merged, np.where(cut, stops, 0).astype(int))
                combined.append(dict(model=model, phase=phase, split=split, schedule=schedule,
                                     detector=f"high_entropy+{low}", **result))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "prefix-results.csv", results)
    write_csv(args.output / "prefix-stopped-responses.csv", details)
    write_csv(args.output / "prefix-by-reason.csv", reason_counts)
    write_csv(args.output / "prefix-combined.csv", combined)
    print(f"Replayed {sum(map(len, records.values()))} responses; wrote results to {args.output}")


if __name__ == "__main__":
    main()
