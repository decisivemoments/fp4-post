"""Compare FP4 response detectors and replay same-question repairs from independent samples."""

import argparse
import csv
import json
import random
import re
import unicodedata
from collections import defaultdict, deque
from itertools import groupby
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from rollout_quality import _simple_tokenize


KINDS = ("all_wrong", "mixed", "all_correct")
STRATEGIES = ("original", "random_for_single", "single", "random_for_context", "context",
              "random_for_single_reward", "single_reward", "random_for_context_reward", "context_reward")
METRICS = ("targeted", "replaced", "proxy_repair", "first_correct", "lost_correct",
           "net_proxy_bad_removed", "correct_change", "normal_correct_change", "normal_wrong_change",
           "attempted_tokens", "retry_correct_available", "retry_normal_available")
FINAL_ANSWER = re.compile(
    r"\\boxed\s*\{[^\n]+\}|(?:final answer\s*[:：]|\bthe answer is\b|答案(?:是|为))\s*\S", re.I
)
UNFINISHED = re.compile(r"(?:\\(?:frac|boxed|sqrt)\s*\{[^}]*|[=+*/\\]|\b(?:and|then|because|we get|we have))\s*$", re.I)
WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)


def script_family(char):
    family = unicodedata.name(char, "").split(" ", 1)[0]
    if family in {"CJK", "HIRAGANA", "KATAKANA", "IDEOGRAPHIC"}:
        return "EAST_ASIAN"
    if family in ("GREEK", "MATHEMATICAL", "MODIFIER", "DOUBLE-STRUCK"):
        return "MATH"
    return family


def noisy_script_tail(text):
    def counts(fragment):
        families = defaultdict(int)
        for char in fragment:
            if char.isalpha() and (family := script_family(char)) != "MATH":
                families[family] += 1
        return families

    if len(text) < 400:
        return False
    head = counts(text[:350])
    if not head:
        return False
    leading = max(head, key=head.get)
    for start in range(len(text) // 2, len(text) - 199, 180):
        tail = counts(text[start:start + 380])
        unfamiliar = [count for family, count in tail.items() if family != leading and count >= 5]
        if len(unfamiliar) >= 2 and sum(unfamiliar) >= 18:
            return True
    return False


def read_jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def write_jsonl(path, rows):
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def response_signals(row):
    text = row["text"].strip()
    tokens = _simple_tokenize(text)
    longest_run = max((sum(1 for _ in run) for _, run in groupby(tokens)), default=0)
    tail = tokens[-160:]
    tail_loop = any(len(tail) >= width * 4 and tail[-width * 4:] == tail[-width:] * 4
                    for width in range(2, 33))
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    repeated_line = max((sum(1 for _ in run) for line, run in groupby(lines) if len(line) >= 16), default=0)
    garbled = sum(char == "�" or not char.isprintable() and not char.isspace() for char in text) >= 3
    capped = row["finish_reason"] == "length"
    answer = bool(FINAL_ANSWER.search(text))
    unfinished = bool(UNFINISHED.search(text)) or text.count("\\[") > text.count("\\]")
    tail_words = WORDS.findall(text[-450:])
    shouty_tail = sum(len(word) >= 5 and word.isascii() and word.isupper() for word in tail_words) >= 8
    return dict(empty=not text, token_loop=longest_run >= 12, tail_loop=tail_loop,
                repeated_line=repeated_line >= 4, garbled=garbled, capped=capped,
                answer_marker=answer, unfinished=unfinished, mixed_script_tail=noisy_script_tail(text),
                shouty_capped_tail=capped and shouty_tail)


def flag_responses(signals):
    single = []
    context = []
    peer_answers = sum(row["answer_marker"] and not row["capped"] for row in signals)
    for row in signals:
        reasons = [key for key in ("empty", "token_loop", "tail_loop", "repeated_line", "garbled",
                                   "mixed_script_tail", "shouty_capped_tail") if row[key]]
        if row["capped"] and not row["answer_marker"] and row["unfinished"]:
            reasons.append("unfinished_at_limit")
        single.append(reasons)
        group_reasons = reasons.copy()
        if not reasons and row["capped"] and not row["answer_marker"] and peer_answers >= 2:
            group_reasons.append("capped_without_answer_while_peers_finish")
        context.append(group_reasons)
    return single, context


def groups_from_file(path, prompts, count):
    rows = read_jsonl(path)
    expected = [(prompt, index) for prompt in prompts for index in range(count)]
    if [(row["prompt_id"], row["generation"]) for row in rows] != expected:
        raise ValueError(f"Unexpected prompt manifest or group size in {path}")
    if any(row["reward"] not in (0, 1) or row["length"] != len(row["token_ids"]) for row in rows):
        raise ValueError(f"Expected binary rewards and matching token lengths in {path}")
    return {prompt: rows[offset * count:(offset + 1) * count] for offset, prompt in enumerate(prompts)}


def completed_panels(root, phase):
    return {(status.parent.parent.name, int(status.parent.name.removeprefix("seed-"))): status.parent
            for status in (root / phase).glob("*/seed-*/run.exit") if status.read_text().strip() == "0"}


def panel_costs(root):
    for phase in ("initial", "retry"):
        for (model, seed), panel in sorted(completed_panels(root, phase).items()):
            timing = panel / "step-0.batches.jsonl"
            if timing.exists():
                rows = read_jsonl(timing)
                yield dict(phase=phase, model=model, seed=seed, batches=len(rows),
                           prompts=sum(row["prompts"] for row in rows),
                           generated_tokens=sum(row["generated_tokens"] for row in rows),
                           decode_iterations=sum(row["decode_iterations"] for row in rows),
                           rollout_seconds=sum(row["rollout_seconds"] for row in rows))


def replay(initial, retry, targets, original_bad, retry_bad, prefer_correct=False):
    final = initial.copy()
    after_bad = original_bad.copy()
    pending = list(targets)
    swaps = []
    order = list(range(len(retry)))
    if prefer_correct:
        order.sort(key=lambda index: -retry[index]["reward"])
    attempted_tokens = sum(row["length"] for row in retry) if prefer_correct and pending else 0
    for index in order:
        if not pending:
            break
        candidate = retry[index]
        if not prefer_correct:
            attempted_tokens += candidate["length"]
        if retry_bad[index]:
            continue
        normal_correct = sum(row["reward"] and not bad_row for row, bad_row in zip(final, after_bad, strict=True))
        eligible = [slot for slot in pending if candidate["reward"] or after_bad[slot]
                    or not final[slot]["reward"] or normal_correct > 1]
        if eligible:
            slot = eligible[0]
            pending.remove(slot)
            swaps.append([slot, index])
            final[slot] = candidate
            after_bad[slot] = False
    initial_correct = sum(row["reward"] for row in initial)
    final_correct = sum(row["reward"] for row in final)
    normal_correct_change = sum(row["reward"] and not bad for row, bad in zip(final, after_bad, strict=True)) - sum(
        row["reward"] and not bad for row, bad in zip(initial, original_bad, strict=True))
    normal_wrong_change = sum(not row["reward"] and not bad for row, bad in zip(final, after_bad, strict=True)) - sum(
        not row["reward"] and not bad for row, bad in zip(initial, original_bad, strict=True))
    return dict(targeted=len(targets), replaced=len(swaps),
                proxy_repair=int(any(original_bad[slot] for slot, _ in swaps)),
                first_correct=int(initial_correct == 0 and final_correct > 0),
                lost_correct=int(final_correct < initial_correct),
                net_proxy_bad_removed=sum(original_bad) - sum(after_bad), correct_change=final_correct - initial_correct,
                normal_correct_change=normal_correct_change, normal_wrong_change=normal_wrong_change,
                attempted_tokens=attempted_tokens, retry_correct_available=int(any(row["reward"] for row in retry)),
                retry_normal_available=int(any(not bad for bad in retry_bad)), swaps=swaps)


def collect(root, prompts, development, retry_count=4):
    initial = completed_panels(root, "initial")
    retries = completed_panels(root, "retry")
    for (model, seed), path in sorted(initial.items()):
        retry_path = retries.get((model, seed + 1000))
        if retry_path is None:
            continue
        first_groups = groups_from_file(path / "step-0.jsonl", prompts, 8)
        retry_groups = groups_from_file(retry_path / "step-0.jsonl", prompts, retry_count)
        for prompt in prompts:
            first, retry = first_groups[prompt], retry_groups[prompt]
            n_correct = sum(row["reward"] for row in first)
            kind = "all_wrong" if n_correct == 0 else "all_correct" if n_correct == len(first) else "mixed"
            signals = [response_signals(row) for row in first]
            single, context = flag_responses(signals)
            retry_flags, _ = flag_responses([response_signals(row) for row in retry])
            original_bad, retry_bad = list(map(bool, single)), list(map(bool, retry_flags))
            single_targets = [i for i, flags in enumerate(single) if flags]
            context_only = [i for i, flags in enumerate(context) if flags and not single[i]]
            choices = dict(original=[], single=single_targets, context=[*single_targets, *context_only])
            rng = random.Random(f"{model}/{seed}/{prompt}")
            order = rng.sample(range(len(first)), k=len(first))
            for name in ("single", "context"):
                choices[f"random_for_{name}"] = order[:len(choices[name])]
            outcomes = {name: replay(first, retry, targets, original_bad, retry_bad)
                        for name, targets in choices.items()}
            outcomes.update({f"{name}_reward": replay(first, retry, targets, original_bad, retry_bad, prefer_correct=True)
                             for name, targets in choices.items() if name != "original"})
            yield dict(model=model, seed=seed, prompt_id=prompt, kind=kind,
                       split="development" if prompt in development else "heldout",
                       single=single, context=context, signals=signals,
                       retry_flags=retry_flags, initial=first, retry=retry, outcomes=outcomes)


def summary_rows(records):
    for split in ("development", "heldout"):
        for model in ["all", *sorted({item["model"] for item in records})]:
            for kind in KINDS:
                subset = [row for row in records if row["split"] == split and row["kind"] == kind
                          and (model == "all" or row["model"] == model)]
                for name in STRATEGIES:
                    outcomes = [row["outcomes"][name] for row in subset]
                    totals = {key: sum(row[key] for row in outcomes) for key in METRICS}
                    yield dict(split=split, model=model, kind=kind, policy=name, groups=len(subset),
                               prompts=len({row["prompt_id"] for row in subset}),
                               flagged_groups=sum(row["targeted"] > 0 for row in outcomes), **totals)


def paired_intervals(records):
    rng = np.random.default_rng(310)
    heldout = [row for row in records if row["split"] == "heldout"]
    for kind in KINDS:
        for method, baseline in (("single", "random_for_single"), ("context", "random_for_context"),
                                 ("context", "single"), ("context_reward", "random_for_context_reward"),
                                 ("context_reward", "single_reward"), ("context_reward", "context")):
            for metric in ("proxy_repair", "first_correct", "correct_change"):
                counts = defaultdict(lambda: [0, 0])
                for row in heldout:
                    if row["kind"] == kind:
                        anchor = counts[row["prompt_id"]]
                        anchor[0] += row["outcomes"][method][metric] - row["outcomes"][baseline][metric]
                        anchor[1] += 1
                if not counts:
                    continue
                data = np.array(list(counts.values()))
                weights = rng.multinomial(len(data), np.full(len(data), 1 / len(data)), size=2000)
                values = weights @ data
                low, high = np.quantile(100 * values[:, 0] / values[:, 1], [0.025, 0.975])
                yield dict(kind=kind, method=method, baseline=baseline, metric=metric, prompts=len(data),
                           delta_per_100_groups=100 * data[:, 0].sum() / data[:, 1].sum(), low=low, high=high)


def audit_panel(records, total, split, questions):
    rng = random.Random(f"audit/{split}/310")
    bins = defaultdict(list)
    for row in records:
        if row["split"] == split:
            bins[row["model"], row["kind"], any(row["context"])].append(row)
    for rows in bins.values():
        rng.shuffle(rows)
    counts = {key: len(value) for key, value in bins.items()}
    bins = {key: deque(value) for key, value in sorted(bins.items())}
    picked = []
    while bins and len(picked) < total:
        for key in list(bins):
            picked.append((key, bins[key].popleft()))
            if not bins[key]:
                del bins[key]
            if len(picked) == total:
                break
    picked_counts = {key: sum(candidate == key for candidate, _ in picked) for key in counts}
    rng.shuffle(picked)
    blind, key_rows = [], []
    for group_id, (stratum, row) in enumerate(picked):
        shuffled = [("initial", item, index) for index, item in enumerate(row["initial"])]
        shuffled.extend(("retry", item, index) for index, item in enumerate(row["retry"]))
        rng.shuffle(shuffled)
        for index, (phase, item, source_index) in enumerate(shuffled):
            audit_id = f"{split}-{group_id:03d}-{index:02d}"
            blind.append(dict(audit_id=audit_id, prompt_id=row["prompt_id"], question=questions[row["prompt_id"]],
                              text=item["text"],
                              label=None, reason=None))
            key_rows.append(dict(audit_id=audit_id, model=row["model"], seed=row["seed"], prompt_id=row["prompt_id"], phase=phase,
                                 generation=source_index, kind=row["kind"], reward=item["reward"],
                                 flagged_stratum=stratum[2], population=counts[stratum], sample=picked_counts[stratum]))
    return blind, key_rows


def score_audit(records, labels_path, keys_path):
    labels = {row["audit_id"]: row["label"] for row in read_jsonl(labels_path)}
    keys = read_jsonl(keys_path)
    valid = {"normal", "degraded", "uncertain"}
    if labels.keys() != {row["audit_id"] for row in keys} or any(value not in valid for value in labels.values()):
        raise ValueError("Every audit row must have a normal, degraded or uncertain label")
    by_group = defaultdict(dict)
    weights = {}
    for row in keys:
        group = row["model"], row["seed"], row["prompt_id"]
        by_group[group][row["phase"], row["generation"]] = labels[row["audit_id"]]
        weights[group] = row["population"] / row["sample"]
    audits = defaultdict(lambda: defaultdict(float))
    for record in records:
        group = record["model"], record["seed"], record["prompt_id"]
        if group not in by_group:
            continue
        marks, weight = by_group[group], weights[group]
        for method, swaps in record["outcomes"].items():
            for model in (record["model"], "all"):
                counters = audits[model, record["kind"], method]
                counters["groups"] += 1
                counters["weighted_groups"] += weight
                improved = False
                for slot, retry in swaps["swaps"]:
                    before, after = marks["initial", slot], marks["retry", retry]
                    if (before, after) == ("degraded", "normal"):
                        counters["verified_swaps"] += 1
                        improved = True
                    if (before, after) == ("normal", "degraded"):
                        counters["harmful_swaps"] += 1
                counters["verified_repaired_groups"] += improved
                counters["weighted_repaired_groups"] += weight * improved
                if method in ("single", "context"):
                    for index, reasons in enumerate(record[method]):
                        mark = marks["initial", index]
                        if mark == "uncertain":
                            outcome = "uncertain"
                        elif mark == "degraded":
                            outcome = "tp" if reasons else "fn"
                        else:
                            outcome = "fp" if reasons else "tn"
                        counters[outcome] += 1
                        counters[f"weighted_{outcome}"] += weight
    fields = ("groups", "weighted_groups", "verified_swaps", "harmful_swaps", "verified_repaired_groups",
              "weighted_repaired_groups", "tp", "fp", "fn", "tn", "uncertain",
              "weighted_tp", "weighted_fp", "weighted_fn", "weighted_tn", "weighted_uncertain")
    for (model, kind, policy), counters in sorted(audits.items()):
        yield dict(model=model, kind=kind, policy=policy, **{field: counters[field] for field in fields})


def save_csv(path, rows):
    rows = list(rows)
    if rows:
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expected-panels", type=int, default=6)
    parser.add_argument("--retry-generations", type=int, choices=(4, 8), default=4)
    parser.add_argument("--shard", type=Path, default=Path("outputs/assets/deepmath-grpo/train-00003-of-00010.parquet"))
    parser.add_argument("--audit-labels", type=Path, help="Completed copy of audit-heldout-blind.jsonl")
    args = parser.parse_args()
    prompts = json.loads((args.root / "prompts.json").read_text())
    development = set(json.loads((args.root / "development.json").read_text()))
    inspected = args.root / "inspected-prompts.json"
    if inspected.exists():
        development.update(json.loads(inspected.read_text()))
    if not development.issubset(prompts):
        parser.error("Development and inspected prompts must belong to the active prompt manifest")
    records = list(collect(args.root, prompts, development, args.retry_generations))
    panels = {(row["model"], row["seed"]) for row in records}
    if len(panels) != args.expected_panels:
        parser.error(f"Expected {args.expected_panels} matched initial/retry panels; found {len(panels)}")
    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output / "group-replay.jsonl", ({
        key: value for key, value in row.items() if key not in ("initial", "retry")
    } for row in records))
    save_csv(args.output / "summary.csv", summary_rows(records))
    save_csv(args.output / "heldout-paired.csv", paired_intervals(records))
    save_csv(args.output / "panel-costs.csv", panel_costs(args.root))
    dataset = pq.read_table(args.shard, columns=["prompt"])["prompt"].to_pylist()
    questions = {prompt: "\n".join(m["content"] for m in dataset[prompt] if m["role"] == "user") for prompt in prompts}
    for split, total in (("development", 24), ("heldout", 48)):
        blind, keys = audit_panel(records, total, split, questions)
        write_jsonl(args.output / f"audit-{split}-blind.jsonl", blind)
        write_jsonl(args.output / f"audit-{split}-key.jsonl", keys)
    if args.audit_labels:
        save_csv(args.output / "audit-verified.csv", score_audit(
            records, args.audit_labels, args.output / "audit-heldout-key.jsonl"))
    print(f"Analyzed {len(records)} groups across {len(panels)} model/seed panels")


if __name__ == "__main__":
    main()
