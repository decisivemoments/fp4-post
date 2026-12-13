"""Start BF16 load only after all eight PPUs stay idle, and yield to real work."""

import argparse
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


QUEUE_SESSIONS = {
    "qad-full-vocab-20261212",
    "qad-matched-rollout-20261212",
    "qad-math15-grpo-20261212",
    "qad-post3-20261211",
    "qad-resume-20261212",
    "qad-svd-extension-20261212",
    "qad-teacher-replay-20261212",
    "qad-7b-zero2-20261211",
}


def log(message):
    print(datetime.now().astimezone().isoformat(timespec="seconds"), message, flush=True)


def parse_telemetry(text):
    devices, processes = text.split("Processes:", maxsplit=1)
    utilization = [int(value) for value in re.findall(r"\d+MiB\s*/\s*\d+MiB\s*\|\s*(\d+)%", devices)]
    if len(utilization) != 8:
        raise ValueError(f"Expected utilization samples from 8 devices, got {len(utilization)}")
    pids = set()
    for line in processes.splitlines():
        match = re.match(r"\|\s*\d+\s+\S+\s+\S+\s+(\d+)\s+", line)
        if match:
            pids.add(int(match[1]))
    if not pids and "No running processes found" not in processes:
        raise ValueError("Could not identify running processes from ppu-smi")
    return utilization, pids


def telemetry(queue_sessions=QUEUE_SESSIONS):
    status = subprocess.check_output(["ppu-smi"], text=True, timeout=15)
    sessions = subprocess.check_output(["tmux", "list-sessions", "-F", "#{session_name}"], text=True, timeout=10)
    utilization, pids = parse_telemetry(status)
    return utilization, pids, sorted(queue_sessions.intersection(sessions.splitlines()))


def descendants(pid):
    tree = {}
    for line in subprocess.check_output(["ps", "-eo", "pid=,ppid="], text=True, timeout=10).splitlines():
        child, parent = map(int, line.split())
        tree.setdefault(parent, set()).add(child)
    found = {pid}
    pending = [pid]
    while pending:
        children = tree.get(pending.pop(), set()) - found
        found.update(children)
        pending.extend(children)
    return found


def stop_load(process):
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=35)
    except subprocess.TimeoutExpired:
        for pid in descendants(process.pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait()


def run_guard(output, deadline, utilization_threshold, queue_sessions):
    idle_since = None
    process = None
    last_report = 0
    stopping = False
    def request_stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGHUP, request_stop)
    log(
        f"watching interval_s=30 required_idle_s=3600 utilization_threshold={utilization_threshold} "
        f"stop_at={deadline.isoformat()} protected_queues={sorted(queue_sessions)}"
    )
    try:
        with (output / "load.log").open("a", encoding="utf-8") as load_log:
            while not stopping and datetime.now().astimezone() < deadline:
                now = time.monotonic()
                if process is not None and process.poll() is not None:
                    log(f"load exited status={process.returncode}; reset idle timer")
                    process = idle_since = None
                try:
                    utilization, pids, queues = telemetry(queue_sessions)
                    foreign = pids - descendants(process.pid) if process is not None else pids
                except (ValueError, OSError, subprocess.SubprocessError) as error:
                    log(f"telemetry unavailable; reset idle timer: {error}")
                    stop_load(process)
                    process = idle_since = None
                    time.sleep(5)
                    continue

                if process is not None and (foreign or queues):
                    log(f"yielding to other work pids={sorted(foreign)} queues={queues}")
                    stop_load(process)
                    process = idle_since = None
                if process is None:
                    if queues or pids or max(utilization) >= utilization_threshold:
                        idle_since = None
                    elif idle_since is None:
                        idle_since = now
                        log(f"started idle timer utilization={utilization}")
                    elif now - idle_since >= 3600:
                        command = [
                            sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", "8",
                            __file__, "--worker",
                        ]
                        process = subprocess.Popen(command, stdout=load_log, stderr=subprocess.STDOUT, start_new_session=True)
                        idle_since = None
                        log(f"starting eight-card load pid={process.pid}")
                if now - last_report >= 300:
                    idle_seconds = int(now - idle_since) if idle_since is not None else 0
                    log(f"utilization={utilization} idle_s={idle_seconds} load={process is not None} queues={queues}")
                    last_report = now
                time.sleep(5 if process is not None else 30)
    finally:
        stop_load(process)
        log("guard stopped")


def run_worker():
    import torch

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    a = torch.full((16384, 16384), 0.5, device="cuda", dtype=torch.bfloat16)
    b = torch.full_like(a, 2)
    out = torch.empty_like(a)
    torch.mm(a, b, out=out)
    torch.cuda.synchronize()
    if out[0, 0].item() != 16384:
        raise RuntimeError("BF16 GEMM verification failed")
    log(f"rank={rank} load started")
    while True:
        for _ in range(8):
            torch.mm(a, b, out=out)
        torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("deadline", nargs="?", type=datetime.fromisoformat)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--utilization-threshold", type=int, default=20)
    parser.add_argument("--queue-session", action="append", default=[])
    args = parser.parse_args()
    if not 1 <= args.utilization_threshold <= 100:
        parser.error("the utilization threshold must be between 1 and 100")
    queue_sessions = QUEUE_SESSIONS.union(args.queue_session)
    if args.worker:
        run_worker()
    elif args.check:
        print(telemetry(queue_sessions))
    else:
        if args.output is None or args.deadline is None or args.deadline.tzinfo is None:
            parser.error("the guard requires an output directory and a timezone-aware deadline")
        run_guard(args.output, args.deadline, args.utilization_threshold, queue_sessions)


if __name__ == "__main__":
    main()
