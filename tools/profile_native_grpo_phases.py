"""Time rollout, reward preparation and training in the regular GRPO entry point."""

import json
import os
import runpy
import sys
from collections import defaultdict
from functools import wraps
from pathlib import Path
from time import perf_counter

import torch
from trl import GRPOTrainer


def main():
    durations = defaultdict(list)
    generations = []
    replay_count = 0

    class CountedGraph(torch.cuda.CUDAGraph):
        def replay(self):
            nonlocal replay_count
            replay_count += 1
            return super().replay()

    def measure(name):
        method = getattr(GRPOTrainer, name)

        @wraps(method)
        def timed(self, *args, **kwargs):
            start_replays = replay_count
            torch.cuda.synchronize()
            start = perf_counter()
            result = method(self, *args, **kwargs)
            torch.cuda.synchronize()
            seconds = perf_counter() - start
            durations[name].append(seconds)
            if name == "_generate_single_turn":
                lengths = [len(ids) for ids in result[0]]
                row = dict(seconds=seconds, graph_replays=replay_count - start_replays,
                           batch=len(lengths), max_tokens=max(lengths), completion_tokens=sum(lengths))
                generations.append(row)
                print("ROLLOUT_PHASE", json.dumps(row), flush=True)
            return result

        setattr(GRPOTrainer, name, timed)

    torch.cuda.CUDAGraph = CountedGraph
    for name in ("training_step", "_generate_and_score_completions", "_generate_single_turn"):
        measure(name)
    # The profiling run is disposable and records only the training configuration and timings.
    GRPOTrainer.save_model = lambda self, *args, **kwargs: None
    entry = Path(__file__).resolve().parents[1] / "src/grpo/grpo.py"
    sys.path.insert(0, str(entry.parent))
    sys.argv[0] = str(entry)
    runpy.run_path(str(entry), run_name="__main__")

    generate = sum(durations["_generate_single_turn"])
    generation_and_score = sum(durations["_generate_and_score_completions"])
    training_step = sum(durations["training_step"])
    summary = dict(rollout_calls=len(generations), graph_replays=replay_count,
                   eager_decode_steps=sum(max(r["max_tokens"] - 1 - r["graph_replays"], 0) for r in generations),
                   generate_seconds=generate, rollout_prepare_and_reward_seconds=generation_and_score - generate,
                   train_micro_batches=len(durations["training_step"]),
                   train_micro_batch_seconds=training_step - generation_and_score,
                   measured_seconds=training_step, rank=int(os.environ.get("RANK", "0")),
                   peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                   peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
    print("GRPO_PHASE_TOTALS", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
