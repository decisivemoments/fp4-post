"""Summarize the two online rollout policies and their fixed held-out evaluations."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean


def read_jsonl(path):
    with path.open() as handle:
        yield from map(json.loads, handle)


def heldout_scores(path):
    scores, counts = Counter(), Counter()
    for row in read_jsonl(path):
        prompt = row["prompt_id"]
        counts[prompt] += 1
        scores[prompt] += row["reward"]
    if len(counts) != 256 or set(counts.values()) != {4}:
        raise ValueError(f"Incomplete held-out G4 evaluation: {path}")
    return dict(heldout_pass_at_1=sum(scores.values()) / 1024,
                heldout_pass_at_4=sum(score > 0 for score in scores.values()) / 256,
                heldout_mixed_groups=sum(0 < score < 4 for score in scores.values()))


def summarize_model(root, arm, model):
    target = root / arm / model
    state = target / "checkpoint-20/trainer_state.json"
    if not (target / "train.ok").is_file() or not state.is_file():
        return None
    history = json.loads(state.read_text())["log_history"]
    logged = [row for row in history if "reward" in row]
    if [row["step"] for row in logged] != list(range(1, 21)):
        raise ValueError(f"Expected all 20 optimizer steps in {state}")
    result = dict(arm=arm, model=model, optimizer_steps=20, step1_reward=logged[0]["reward"],
                  last5_reward=mean(row["reward"] for row in logged[-5:]),
                  last5_mixed_rate=mean(1 - row["frac_reward_zero_std"] for row in logged[-5:]),
                  measured_step_seconds=sum(row["step_time"] for row in logged))
    result.update(dict(repair_groups="", initial_completion_tokens="", retry_tokens="", replacements="",
                       first_correct_groups="", mixed_groups_before="", mixed_groups_after=""))
    if arm == "repair":
        rows = [row for p in sorted(target.glob("rollout-repair-rank*.jsonl")) for row in read_jsonl(p)]
        groups = [group for row in rows for group in row["groups"]]
        if len(groups) != 640:
            raise ValueError(f"Expected 640 G8 groups for the 20-step repair run: {target}")
        result.update(repair_groups=len(groups), initial_completion_tokens=sum(row["initial_tokens"] for row in rows),
                      retry_tokens=sum(row["retry_tokens"] for row in rows),
                      replacements=sum(group["replaced"] for group in groups),
                      first_correct_groups=sum(group["first_correct"] for group in groups),
                      mixed_groups_before=sum(0 < group["before_correct"] < 8 for group in groups),
                      mixed_groups_after=sum(0 < group["after_correct"] < 8 for group in groups))
    result.update(heldout_pass_at_1="", heldout_pass_at_4="", heldout_mixed_groups="")
    if (target / "heldout.ok").is_file():
        result.update(heldout_scores(target / "heldout/step-20.jsonl"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = [row for arm in ("baseline", "repair") for model in ("qwen2.5-0p5", "qwen2.5-math-1p5", "qwen3-1p7")
              if (row := summarize_model(args.root, arm, model)) is not None]
    if not result:
        parser.error("No completed 20-step training runs")
    with (args.root / "online-repair-summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    print(f"Summarized {len(result)} completed online training runs")


if __name__ == "__main__":
    main()
