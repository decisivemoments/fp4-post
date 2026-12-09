"""Compare the six-model G8 downstream panel on exactly matched BF16 prompts."""

import argparse
import csv
import json
import re
from math import comb
from pathlib import Path


MODELS = ("qwen2.5-0p5", "qwen2.5-math-1p5", "qwen2.5-math-7b", "qwen3-0p6", "qwen3-1p7", "qwen3-4b")
TASKS = {"aime24": 30, "aime25": 30, "amc": 134, "math_500": 500, "gpqa_diamond": 198}
TIMEOUT_PREDICTION = r"\sum_{k=0}^{1011} (-1)^k \binom{2023}{2k} t^{2k}"
FINAL_BOXED_OPTION = re.compile(
    r"\\(?:boxed|fbox)\{\s*([A-D])\s*\}\s*(?:(?:\\[)\]]|\$\$?|[.。*])\s*)*\Z"
)


def read_json(path):
    return json.loads(path.read_text())


def completed_attempt(state, timeout_attempt):
    marker = state / "complete"
    if marker.is_file():
        return Path(marker.read_text().strip())
    if timeout_attempt is not None and timeout_attempt.parent == state:
        return timeout_attempt
    raise RuntimeError(f"Missing completed BF16 state: {state}")


def load_scores(attempt, task, timeout_attempt, gpqa_final_boxed=False):
    reuse_map = read_json(attempt / "reused-reports.json")
    report = Path(reuse_map[task]) if task in reuse_map else next(attempt.glob(f"reports/*/{task}.json"))
    payload = read_json(report)
    metric = next(x for x in payload["metrics"] if x["identity"] == payload["primary_metric_identity"])
    reviews = report.parents[2] / "reviews" / report.parent.name
    scores, adjudications, official_correct = {}, 0, 0
    gpqa_counts = dict(official_extracted=0, recovered_options=0, recovered_correct=0)
    for review in sorted(reviews.glob(f"{task}_*.jsonl")):
        with review.open() as handle:
            for row in map(json.loads, handle):
                score = row["sample_score"]["score"]
                prompt = [(message["role"], message["content"]) for message in row["messages"]
                          if message["role"] != "assistant"]
                key = (review.stem, row["index"])
                if key in scores:
                    raise ValueError(f"Duplicate review in {review}: {key}")
                if score["status"] == "success":
                    [value] = score["value"].values()
                    if value not in (0, 1):
                        raise ValueError(f"Nonbinary accuracy in {review}: {key}")
                    official_correct += value
                    if task == "gpqa_diamond" and gpqa_final_boxed:
                        extracted = score["extracted_prediction"]
                        gpqa_counts["official_extracted"] += bool(extracted)
                        match = FINAL_BOXED_OPTION.search(score["prediction"]) if not extracted else None
                        if match:
                            value = int(row["target"] == [match[1]])
                            gpqa_counts["recovered_options"] += 1
                            gpqa_counts["recovered_correct"] += value
                elif (attempt == timeout_attempt and review.name == "amc_amc23.jsonl" and row["index"] == 20
                      and score["extracted_prediction"] == TIMEOUT_PREDICTION and row["target"] == ["-1"]
                      and "scoring deadline" in score["metadata"].get("accuracy", "")):
                    # The extracted polynomial equals 1 at t=0, so it cannot equal the target constant -1.
                    value = 0
                    adjudications += 1
                else:
                    raise ValueError(f"Unresolved review in {review}: {key}")
                scores[key] = (prompt, row["target"], int(value))
    if (len(scores) != TASKS[task] or metric["num"] + adjudications != TASKS[task]
            or metric["num_correct"] != official_correct):
        raise ValueError(f"Report coverage differs from its verified reviews: {report}")
    return scores, adjudications, gpqa_counts


def exact_mcnemar(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / (1 << n))


def compare(root, timeout_attempt, gpqa_final_boxed=False):
    rows = []
    for model in MODELS:
        attempts = [
            completed_attempt(root / "direct-g8/downstream-bf16" / model / "direct/step-0", timeout_attempt),
            completed_attempt(root / "direct-g8/downstream-bf16" / model / "direct/step-20", timeout_attempt),
            completed_attempt(root / "dynamic-local-mean16-g8/downstream-bf16" / model /
                              "dynamic_local_mean_16/step-20", timeout_attempt),
        ]
        metadata = [read_json(attempt / "native-eval.json") for attempt in attempts]
        checkpoint_paths = [
            root / "direct-g8" / model / "direct/checkpoint-20",
            root / "dynamic-local-mean16-g8" / model / "dynamic_local_mean_16/checkpoint-20",
        ]
        if (any(run["mode"] != "bf16" or run["limit"] is not None for run in metadata)
                or len({(run["model"], run["batch"], run["evalscope_version"]) for run in metadata}) != 1
                or metadata[0]["checkpoint"] is not None
                or any(not run["checkpoint"] or Path(run["checkpoint"]).resolve() != path.resolve()
                       for run, path in zip(metadata[1:], checkpoint_paths, strict=True))):
            raise ValueError(f"Incomparable BF16 evaluation settings: {model}")
        for task, n in TASKS.items():
            if gpqa_final_boxed and task != "gpqa_diamond":
                continue
            if any(run["dataset_sources"][task] != metadata[0]["dataset_sources"][task] for run in metadata):
                raise ValueError(f"Incomparable dataset source: {model} {task}")
            (initial, initial_manual, initial_audit), (direct, direct_manual, direct_audit), (
                dynamic, dynamic_manual, dynamic_audit
            ) = [
                load_scores(attempt, task, timeout_attempt, gpqa_final_boxed) for attempt in attempts
            ]
            if (initial.keys() != direct.keys() or direct.keys() != dynamic.keys()
                    or any(initial[key][:2] != direct[key][:2] or direct[key][:2] != dynamic[key][:2] for key in direct)):
                raise ValueError(f"Prompt or reference mismatch: {model} {task}")
            deltas = [dynamic[key][2] - direct[key][2] for key in direct]
            wins, losses = deltas.count(1), deltas.count(-1)
            row = dict(
                model=model, dataset=task, questions=n, batch=metadata[0]["batch"],
                initial_correct=sum(item[2] for item in initial.values()),
                direct_correct=sum(item[2] for item in direct.values()),
                dynamic_correct=sum(item[2] for item in dynamic.values()),
                dynamic_minus_direct_pp=round(100 * (wins - losses) / n, 6),
                dynamic_only_correct=wins, direct_only_correct=losses,
                mcnemar_exact_p=round(exact_mcnemar(wins, losses), 8),
                manually_adjudicated_count=initial_manual + direct_manual + dynamic_manual,
            )
            if gpqa_final_boxed:
                for stage, audit in zip(("initial", "direct", "dynamic"),
                                        (initial_audit, direct_audit, dynamic_audit), strict=True):
                    row.update({f"{stage}_{key}": value for key, value in audit.items()})
            rows.append(row)
    # Adjust across the emitted set of model/task comparisons.
    adjusted = 0.0
    for rank, row in enumerate(sorted(rows, key=lambda row: row["mcnemar_exact_p"])):
        adjusted = max(adjusted, min(1.0, row["mcnemar_exact_p"] * (len(rows) - rank)))
        row["mcnemar_holm_p"] = round(adjusted, 8)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qwen3-4b-timeout-attempt", type=Path)
    parser.add_argument("--gpqa-final-boxed", action="store_true",
                        help="Audit only GPQA with an explicit terminal boxed option fallback.")
    args = parser.parse_args()
    rows = compare(args.root, args.qwen3_4b_timeout_attempt, args.gpqa_final_boxed)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
