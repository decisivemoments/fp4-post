#!/usr/bin/env python3
"""Keep the hundred-step milestones and one rolling ZeRO-2 checkpoint."""

import argparse
import fcntl
import json
import re
import shutil
import time
from datetime import datetime
from pathlib import Path


def checkpoint_files(checkpoint: Path, step: int, ranks: int):
    tag = f"global_step{step}"
    zero = checkpoint / tag
    return [
        checkpoint / "trainer_state.json",
        checkpoint / "latest",
        checkpoint / "model.safetensors",
        checkpoint / "scheduler.pt",
        zero / "mp_rank_00_model_states.pt",
        *[checkpoint / f"rng_state_{rank}.pth" for rank in range(ranks)],
        *[zero / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt" for rank in range(ranks)],
    ]


def signature(checkpoint: Path, step: int, ranks: int):
    """Return a fingerprint only when the expected resume files are present."""
    files = checkpoint_files(checkpoint, step, ranks)
    try:
        state = json.loads(files[0].read_text())
        if state.get("global_step") != step or files[1].read_text().strip() != f"global_step{step}":
            return None
        index = checkpoint / "model.safetensors.index.json"
        if index.exists():
            weights = json.loads(index.read_text())["weight_map"]
            shards = sorted(set(weights.values()))
            if not shards or any(not re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", x) for x in shards):
                return None
            if shards != [f"model-{i:05d}-of-{len(shards):05d}.safetensors" for i in range(1, len(shards)+1)]:
                return None
            files.remove(checkpoint / "model.safetensors")
            files.extend([index, *(checkpoint / name for name in shards)])
        stats = [file.stat() for file in files]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    if all(stat.st_size > 0 for stat in stats):
        return tuple((stat.st_size, stat.st_mtime_ns) for stat in stats)
    return None


def log(message: str):
    print(f"{datetime.now().astimezone().isoformat(timespec='seconds')} {message}", flush=True)


def guard(output: Path, ranks: int, final_step: int, interval: float, keep=()):
    previous = {}
    last_reported_step = None
    while True:
        checkpoints = {}
        for path in output.iterdir():
            match = re.fullmatch(r"checkpoint-([1-9][0-9]*)", path.name)
            if match and not path.is_symlink() and path.is_dir():
                checkpoints[int(match[1])] = path
        current = {}
        for step, path in checkpoints.items():
            fingerprint = signature(path, step, ranks)
            if fingerprint is not None:
                current[step] = fingerprint
        complete = [step for step, value in current.items() if previous.get(step) == value]
        previous = current
        if complete:
            newest = max(complete)
            if newest != last_reported_step:
                log(f"confirmed checkpoint-{newest}")
                last_reported_step = newest
            cleanup_failed = False
            for step in sorted(complete):
                if step not in keep and step < newest and step % 10 == 0 and step % 100 != 0:
                    path = checkpoints[step]
                    retired = output / f".retired-{path.name}"
                    try:
                        path.rename(retired)
                    except OSError as error:
                        cleanup_failed = True
                        log(f"could not retire {path.name}: {error}")
            for retired in output.glob(".retired-checkpoint-*"):
                if re.fullmatch(r"\.retired-checkpoint-[1-9][0-9]*", retired.name) and not retired.is_symlink():
                    try:
                        shutil.rmtree(retired)
                        log(f"removed {retired.name.removeprefix('.retired-')} after checkpoint-{newest}")
                    except OSError as error:
                        cleanup_failed = True
                        log(f"could not remove {retired.name}: {error}")
            if newest == final_step and not cleanup_failed:
                return
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ranks", required=True, type=int)
    parser.add_argument("--final-step", required=True, type=int)
    parser.add_argument("--interval", type=float, default=30)
    parser.add_argument("--keep-step", type=int, action="append", default=[])
    args = parser.parse_args()
    if min(args.ranks, args.final_step, args.interval, *args.keep_step) <= 0:
        parser.error("ranks, final step and interval must be positive")
    with (args.output / ".checkpoint-guard.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        log(f"watching {args.output}, {args.ranks} ranks, interval {args.interval:g}s")
        guard(args.output, args.ranks, args.final_step, args.interval, args.keep_step)


if __name__ == "__main__":
    main()
