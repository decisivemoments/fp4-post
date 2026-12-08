"""Screen labels for predicting retry success among all-wrong FP4 rollout groups."""

import argparse
import csv
import json
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np

from analyze_bypass_resampling import load_groups
from rollout_quality import _simple_tokenize


def labels_for_group(group):
    short, truncated, looping, tail_phrase, malformed, language, no_box, decorated = [], [], [], [], [], [], [], []
    for row in group:
        text = row["text"].strip()
        tokens = _simple_tokenize(text)
        tail = tokens[-120:]
        short.append(row["length"] <= 32)
        truncated.append(not row["terminated"])
        looping.append(any(sum(1 for _ in run) >= 7 for _, run in groupby(tokens)))
        tail_phrase.append(any(len(tail) >= 4 * width and tail[-4 * width:] == tail[-width:] * 4
                               for width in range(2, 21)))
        malformed.append(sum(ch == "�" or (not ch.isprintable() and not ch.isspace()) for ch in text) >= 2)
        language.append(sum("\u4e00" <= ch <= "\u9fff" for ch in text) >= 8
                        and sum(ch.isascii() and ch.isalpha() for ch in text) >= 8)
        no_box.append("\\boxed{" not in text)
        decorated.append(sum("\U0001f300" <= ch <= "\U0001faff" for ch in text) >= 3)
    return {
        "any_short_32": any(short),
        "any_truncated": any(truncated),
        "majority_truncated": sum(truncated) >= 3,
        "all_truncated": all(truncated),
        "any_single_token_loop": any(looping),
        "majority_single_token_loop": sum(looping) >= 3,
        "any_tail_phrase_loop": any(tail_phrase),
        "any_malformed_chars": any(malformed),
        "any_mixed_chinese_english": any(language),
        "any_emoji_cluster": any(decorated),
        "all_missing_box": all(no_box),
        "at_least_two_distinct_failures": sum(any(signal) for signal in
                                            (short, truncated, looping, tail_phrase, malformed, decorated)) >= 2,
    }


def collect(root, prompts):
    panels = defaultdict(list)
    for model in sorted((root / "rollout").glob("qwen*")):
        modes = defaultdict(dict)
        for status in sorted(model.glob("seed-*/*/run.exit")):
            if status.read_text().strip() == "0":
                modes[status.parent.name][int(status.parent.parent.name.removeprefix("seed-"))] = status.parent
        for mode, folders in sorted(modes.items()):
            if folders.keys() != {42, 43, 44}:
                continue
            groups = {seed: load_groups(folder, prompts) for seed, folder in folders.items()}
            for source, retry in ((42, 43), (43, 44), (44, 42)):
                for index, (initial, future) in enumerate(zip(groups[source], groups[retry], strict=True)):
                    if not any(row["reward"] for row in initial):
                        panels[model.name, mode, source].append(
                            (index, int(future[0]["reward"]), future[0]["length"], labels_for_group(initial))
                        )
            print(f"Scanned {model.name}/{mode}", flush=True)
    return panels


def compare(panels, label, selected_ids, weights=None):
    flagged = unflagged = flagged_correct = unflagged_correct = flagged_tokens = unflagged_tokens = 0
    expected = actual = matched = 0
    models = set()
    estimates = []
    for (model, _, _), rows in panels.items():
        counts = np.zeros((4, len(selected_ids)), dtype=float)
        for index, correct, tokens, flags in rows:
            if not selected_ids[index]:
                continue
            if flags[label]:
                flagged += 1
                flagged_correct += correct
                flagged_tokens += tokens
                counts[:2, index] = 1, correct
            else:
                unflagged += 1
                unflagged_correct += correct
                unflagged_tokens += tokens
                counts[2:, index] = 1, correct
        yes, ys, no, ns = counts.sum(axis=1)
        if yes and no:
            expected += yes * ns / no
            actual += ys
            matched += yes
            models.add(model)
            estimates.append(counts)
    result = dict(flagged=flagged, unflagged=unflagged, flagged_correct=flagged_correct,
                  unflagged_correct=unflagged_correct, matched_flagged=int(matched), matched_models=len(models),
                  flagged_retry_tokens=flagged_tokens, unflagged_retry_tokens=unflagged_tokens,
                  adjusted_delta_pp=100 * (actual - expected) / matched if matched else None,
                  ci95_low_pp=None, ci95_high_pp=None)
    if weights is not None and estimates:
        y, ys, n, ns = (np.stack(estimates) @ weights.T).transpose(1, 0, 2)
        valid = (n > 0) & (y > 0)
        counterfactual = np.divide(y * ns, n, where=valid, out=np.zeros_like(y))
        total = np.where(valid, y, 0).sum(axis=0)
        delta = np.divide((np.where(valid, ys, 0) - counterfactual).sum(axis=0), total,
                          where=total > 0, out=np.full(len(total), np.nan))
        result["ci95_low_pp"], result["ci95_high_pp"] = 100 * np.nanquantile(delta, [0.025, 0.975])
    return result


def save_csv(path, output):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=output[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prompts = json.loads((args.root / "prompts.json").read_text())
    panels = collect(args.root, prompts)
    labels = next(row[3] for rows in panels.values() for row in rows)
    split = np.random.default_rng(310).permutation(len(prompts))
    development = np.zeros(len(prompts), dtype=bool)
    development[split[:len(prompts) // 2]] = True
    heldout = ~development
    n_heldout = int(heldout.sum())
    weights = np.random.default_rng(127).multinomial(n_heldout, heldout / n_heldout, size=10_000)
    discovery = {label: compare(panels, label, development) for label in labels}
    shortlist = sorted((label for label, row in discovery.items()
                        if row["matched_flagged"] >= 80 and row["matched_models"] >= 3),
                       key=lambda label: abs(discovery[label]["adjusted_delta_pp"]), reverse=True)[:3]
    output = []
    for label, row in discovery.items():
        output.append(dict(label=label, split="discovery", model="all", shortlisted=label in shortlist, **row))
        output.append(dict(label=label, split="heldout", model="all", shortlisted=label in shortlist,
                           **compare(panels, label, heldout, weights if label in shortlist else None)))
    for label in shortlist:
        for model in sorted({key[0] for key in panels}):
            subset = {key: rows for key, rows in panels.items() if key[0] == model}
            output.append(dict(label=label, split="heldout", model=model, shortlisted=True,
                               **compare(subset, label, heldout, weights)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_csv(args.output, output)
    print(f"{len(panels)} model/mode/seed strata; shortlisted {', '.join(shortlist)}", flush=True)


if __name__ == "__main__":
    main()
