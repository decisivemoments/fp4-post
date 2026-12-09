"""Compare absolute and leave-one-out relative entropy signals in FP4 rollout groups."""

import argparse
import csv
from collections import defaultdict
from itertools import batched
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, rel_entr

from analyze_native_rollout_probabilities import auc, plt, read_rows, write_csv
from eval_native_rollout_prefix_stop import LABELS, fit_threshold


WINDOW = 64
SCOPES = ("full", "capped", "prefix256", "prefix512")
LABEL_FAMILIES = ("any", *LABELS)
HISTOGRAM_BINS = np.array([0, .01, .05, .2, .5, 1, 2, 3, 4, 5, 6, 8, 10, np.inf])


def trajectory_features(row, stop):
    ids = row["token_ids"]
    if stop is None:
        stop = len(ids) - (row["finish_reason"] == "eos" and len(ids) > 1)
    entropy = np.asarray(row["token_entropy_nats"][:stop])
    surprise = -np.asarray(row["sampled_token_logprobs"][:stop])
    features = {}
    for prefix, values in (("entropy", entropy), ("surprisal", surprise)):
        first, tail = values[:WINDOW].mean(), values[-WINDOW:].mean()
        p10, p50, p90 = np.quantile(values, [.10, .50, .90])
        cumulative = np.r_[0, np.cumsum(values)]
        width = min(WINDOW, len(values))
        window_means = (cumulative[width:] - cumulative[:-width]) / width
        features.update({f"{prefix}_{key}": val for key, val in dict(
            mean=values.mean(), tail=tail, shift=tail-first, std=values.std(), p10=p10, p50=p50, p90=p90,
            min_window=window_means.min(), max_window=window_means.max(),
        ).items()})
    features["entropy_low_fraction"] = (entropy < .05).mean()
    features["entropy_high_fraction"] = (entropy >= 5).mean()
    histogram = np.histogram(entropy, bins=HISTOGRAM_BINS)[0] / len(entropy)
    return features, histogram


def peer_features(group):
    names = list(group[0]["absolute"])
    absolute = np.array([[row["absolute"][name] for name in names] for row in group])
    histograms = np.array([row["histogram"] for row in group])
    for index, row in enumerate(group):
        others = np.arange(len(group)) != index
        peers = absolute[others]
        center = np.median(peers, axis=0)
        delta = absolute[index] - center
        mad = np.median(np.abs(peers - center), axis=0)
        floor = np.asarray([.02 if name.endswith("_fraction") else .1 for name in names])
        rank = ((peers < absolute[index]).mean(axis=0) + .5 * (peers == absolute[index]).mean(axis=0)) - .5
        histogram = histograms[index]
        peer_histogram = histograms[others].mean(axis=0)
        midpoint = (histogram + peer_histogram) / 2
        row["relative"] = {
            f"{kind}_{name}": value
            for kind, values in (("delta", delta), ("abs_delta", np.abs(delta)),
                                 ("robust_z", delta / np.maximum(1.4826 * mad, floor)), ("rank", rank))
            for name, value in zip(names, values, strict=True)
        }
        row["relative"]["entropy_histogram_js"] = (
            rel_entr(histogram, midpoint).sum() + rel_entr(peer_histogram, midpoint).sum()
        ) / 2


def load(root):
    labels = {}
    with (root / "probability-analysis/response-features.csv").open() as handle:
        for line in csv.DictReader(handle):
            if line["phase"] == "initial":
                key = line["model"], int(line["seed"]), int(line["prompt_id"]), int(line["generation"])
                labels[key] = line
    strata = defaultdict(list)
    for panel in sorted((root / "initial").glob("*/seed-*/step-0.jsonl")):
        model = panel.parent.parent.name
        seed = int(panel.parent.name.removeprefix("seed-"))
        for raw in batched(read_rows(panel), 8):
            prompts = {item["prompt_id"] for item in raw}
            if len(prompts) != 1 or [item["generation"] for item in raw] != list(range(8)):
                raise ValueError(f"Expected contiguous G8 groups in {panel}")
            prompt = prompts.pop()
            group = []
            for row in raw:
                label = labels.pop((model, seed, prompt, row["generation"]))
                if int(label["length"]) != row["length"] or float(label["reward"]) != row["reward"]:
                    raise ValueError("Probability rows and terminal labels disagree")
                group.append(dict(seed=seed, prompt=prompt, generation=row["generation"], split=label["split"],
                                  length=row["length"], correct=bool(row["reward"]),
                                  reasons=set(filter(None, label["reasons"].split("|")))))
            full = [trajectory_features(row, None) for row in raw]
            for scope in SCOPES:
                stop = int(scope.removeprefix("prefix")) if scope.startswith("prefix") else None
                indexes = [i for i, row in enumerate(raw) if (
                    row["length"] > stop if stop is not None else
                    row["finish_reason"] == "length" if scope == "capped" else True
                )]
                if len(indexes) < 3:
                    continue
                selected = []
                for i in indexes:
                    absolute, histogram = full[i] if stop is None else trajectory_features(raw[i], stop)
                    selected.append(dict(**group[i], absolute=absolute, histogram=histogram, peers=len(indexes) - 1))
                peer_features(selected)
                strata[model, scope].extend(selected)
        print(f"Built absolute and peer features for {model}/{seed}", flush=True)
    if labels or sum(len(rows) for (_, scope), rows in strata.items() if scope == "full") != 12288:
        raise ValueError("Expected 12,288 original G8 answers with matching labels")
    return strata


def average_precision(score, target):
    if not target.any():
        return float("nan")
    order = np.argsort(-score, kind="stable")
    last = np.r_[np.flatnonzero(np.diff(score[order]) != 0), len(order) - 1]
    hits = np.cumsum(target[order])[last]
    return float(np.sum(np.diff(np.r_[0, hits]) * hits / (last + 1)) / hits[-1])


def bootstrap_ap(scores, target, prompt_weights):
    order = np.argsort(-scores, kind="stable")
    last = np.r_[np.flatnonzero(np.diff(scores[order]) != 0), len(order) - 1]
    weights = prompt_weights[:, order]
    seen = np.cumsum(weights, axis=1)[:, last]
    hits = np.cumsum(weights * target[order], axis=1)[:, last]
    precision = np.divide(hits, seen, out=np.zeros_like(hits, dtype=float), where=seen > 0)
    increments = np.diff(hits, axis=1, prepend=0)
    return np.divide((increments * precision).sum(axis=1), hits[:, -1],
                     out=np.full(len(hits), np.nan), where=hits[:, -1] > 0)


def target_labels(rows, family):
    if family == "any":
        return np.array([bool(row["reasons"]) for row in rows])
    return np.array([not row["reasons"].isdisjoint(LABELS[family]) for row in rows])


def fit_logistic(train, labels, test):
    center, scale = train.mean(axis=0), np.maximum(train.std(axis=0), 1e-8)
    X = np.column_stack([np.ones(len(train)), np.clip((train - center) / scale, -8, 8)])
    Y = np.column_stack([np.ones(len(test)), np.clip((test - center) / scale, -8, 8)])
    def loss(weights):
        value = X @ weights
        error = expit(value) - labels
        gradient = (X.T @ error) / len(X)
        gradient[1:] += .04 * weights[1:]
        return (np.logaddexp(0, value) - labels * value).mean() + .02 * (weights[1:] @ weights[1:]), gradient
    fitted = minimize(loss, np.zeros(X.shape[1]), method="L-BFGS-B", jac=True)
    if not fitted.success:
        raise RuntimeError(f"Logistic fit did not converge: {fitted.message}")
    return X @ fitted.x, Y @ fitted.x


def ranking_metrics(rows, scores, target):
    by_prompt = defaultdict(list)
    for i, row in enumerate(rows):
        by_prompt[row["prompt"], row["seed"]].append(i)
    pair_wins, pairs, top_hits, group_count = 0.0, 0, 0.0, 0
    for members in by_prompt.values():
        idx = np.asarray(members)
        positives = scores[idx[target[idx]]]
        negatives = scores[idx[~target[idx]]]
        if not len(positives) or not len(negatives):
            continue
        margins = positives[:, None] - negatives
        pair_wins += (margins > 0).sum() + .5 * (margins == 0).sum()
        pairs += margins.size
        top = idx[scores[idx] == scores[idx].max()]
        top_hits += target[top].mean()
        group_count += 1
    return dict(matched_groups=group_count, within_group_auc=pair_wins/pairs if pairs else "",
                within_group_top1=top_hits/group_count if group_count else "")


def compare(strata):
    fitted, features, cuts, intervals = [], [], [], []
    rng = np.random.default_rng(310)
    for (model, scope), rows in sorted(strata.items()):
        development = [row for row in rows if row["split"] == "development"]
        heldout = [row for row in rows if row["split"] == "heldout"]
        selectors = {kind: list(rows[0][kind]) for kind in ("absolute", "relative")}
        matrices = {kind: [np.array([[row[kind][name] for name in names] for row in panel])
                           for panel in (development, heldout)] for kind, names in selectors.items()}
        clean = [np.array([not row["reasons"] for row in panel]) for panel in (development, heldout)]
        correct = [np.array([row["correct"] for row in panel]) for panel in (development, heldout)]
        for family in LABEL_FAMILIES:
            target = [target_labels(panel, family) for panel in (development, heldout)]
            if not target[0].any() or not target[1].any():
                continue
            keys = dict(model=model, scope=scope, family=family)
            pairs = {}
            for kind, (train, test) in matrices.items():
                candidates = []
                for j, name in enumerate(selectors[kind]):
                    direction = max((1, -1), key=lambda sign: average_precision(sign * train[:, j], target[0]))
                    a, b = direction * train[:, j], direction * test[:, j]
                    candidates.append((average_precision(a, target[0]), name, a, b))
                    features.append(dict(**keys, kind=kind, feature=name, direction=direction,
                                         development_ap=candidates[-1][0], heldout_ap=average_precision(b, target[1]),
                                         heldout_auc=float(auc(b[:, None], target[1])[0]),
                                         **ranking_metrics(heldout, b, target[1])))
                _, name, a, b = max(candidates, key=lambda item: item[0])
                pairs[f"best_{kind}"] = a, b, name
                pairs[f"logistic_{kind}"] = (*fit_logistic(train, target[0], test), "")
            pairs["logistic_combined"] = (*fit_logistic(
                np.column_stack([matrix[0] for matrix in matrices.values()]), target[0],
                np.column_stack([matrix[1] for matrix in matrices.values()]),
            ), "")
            if scope in ("prefix512", "full", "capped"):
                prompts, inverse = np.unique([row["prompt"] for row in heldout], return_inverse=True)
                weights = rng.multinomial(len(prompts), np.full(len(prompts), 1 / len(prompts)), size=1000)[:, inverse]
                baseline = pairs["logistic_absolute"][1]
                baseline_bootstrap = bootstrap_ap(baseline, target[1], weights)
                for policy in ("logistic_relative", "logistic_combined"):
                    score = pairs[policy][1]
                    sample = bootstrap_ap(score, target[1], weights) - baseline_bootstrap
                    low, high = np.nanquantile(sample, [.025, .975])
                    intervals.append(dict(**keys, policy=policy, prompts=len(prompts),
                                          delta_ap=average_precision(score, target[1]) - average_precision(baseline, target[1]),
                                          low95=low, high95=high))
            for policy, (a, b, name) in pairs.items():
                row = dict(**keys, policy=policy, selected_feature=name, responses=len(heldout),
                           positives=int(target[1].sum()), heldout_ap=average_precision(b, target[1]),
                           heldout_auc=float(auc(b[:, None], target[1])[0]), **ranking_metrics(heldout, b, target[1]))
                if scope.startswith("prefix"):
                    step = int(scope.removeprefix("prefix"))
                    threshold = fit_threshold((np.array([step]), a[:, None], np.ones(len(a), bool),
                                               target[0], clean[0], correct[0]), .01)
                    flagged = b >= threshold
                    found = flagged & target[1]
                    row.update(threshold=threshold if np.isfinite(threshold) else "disabled",
                               cuts=int(flagged.sum()), target_hits=int(found.sum()),
                               unflagged_cuts=int((flagged & clean[1]).sum()),
                               correct_cuts=int((flagged & correct[1]).sum()),
                               correct_eligible=int(correct[1].sum()),
                               median_target_tokens_early=np.median([item["length"] - step for item, hit in
                                                                    zip(heldout, found, strict=True) if hit])
                               if found.any() else "")
                    for item, selected in zip(heldout, flagged, strict=True):
                        if selected:
                            cuts.append(dict(**keys, policy=policy, seed=item["seed"], prompt_id=item["prompt"],
                                             generation=item["generation"], correct=item["correct"],
                                             stop_token=step, original_length=item["length"],
                                             reasons="|".join(sorted(item["reasons"]))))
                else:
                    row.update(dict.fromkeys(("threshold", "cuts", "target_hits", "unflagged_cuts", "correct_cuts",
                                              "correct_eligible", "median_target_tokens_early"), ""))
                fitted.append(row)
        print(f"Compared absolute and peer scores for {model}/{scope}", flush=True)
    return fitted, features, cuts, intervals


def plot_results(fitted, output):
    policies = ("logistic_absolute", "logistic_relative", "logistic_combined")
    legends = ("Absolute", "Relative to peers", "Combined")
    colors = ("#37689c", "#b65c32", "#41936b")
    models = sorted({row["model"] for row in fitted})
    fig, axes = plt.subplots(2, len(models), figsize=(11, 7), squeeze=False)
    index = {(row["model"], row["scope"], row["family"], row["policy"]): row for row in fitted}
    for col, model in enumerate(models):
        for row, (metric, label) in enumerate((("heldout_ap", "Average precision"), ("within_group_auc", "Within-group AUC"))):
            ax = axes[row, col]
            for shift, (policy, leg, color) in enumerate(zip(policies, legends, colors, strict=True)):
                values = [index[model, "prefix512", family, policy][metric] for family in LABEL_FAMILIES]
                ax.bar(np.arange(3) + (shift-1)*.23, values, width=.21, label=leg, color=color)
            ax.set(xticks=np.arange(3), xticklabels=("Any flag", "Garbled", "Loop"), ylim=(0, 1), ylabel=label)
            if row == 0:
                ax.set_title(model)
            ax.grid(axis="y", alpha=.2)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Held-out rollouts: only the first 512 tokens, at least two live peers")
    fig.tight_layout()
    fig.savefig(output / "prefix512-peer-comparison.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fitted, features, cuts, intervals = compare(load(args.root))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "peer-model-comparison.csv", fitted)
    write_csv(args.output / "peer-feature-comparison.csv", features)
    write_csv(args.output / "peer-prefix-cuts.csv", cuts)
    write_csv(args.output / "peer-ap-paired.csv", intervals)
    plot_results(fitted, args.output)
    print(f"Saved peer comparisons to {args.output}", flush=True)


if __name__ == "__main__":
    main()
