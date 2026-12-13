"""Archive training evidence without copying weights, datasets, or runtime caches."""
import argparse
import ast
from collections import defaultdict
import csv
from datetime import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
from statistics import mean
import tarfile

IGNORED_DIRS = {
    "__pycache__", "merged", "triton", "token_cache", "teacher_cache", "teacher-cache",
    "teacher-cache-1.7b", "teacher-short", ".git",
}
CHECKPOINT_FILES = {"trainer_state.json", "qat_resume_state.json", "latest", "training_arguments.json"}
EVIDENCE_JSON = {
    "completed.json", "summary.json", "trainer_state.json", "eval_results.json",
    "all_results.json", "model_arguments.json", "dataset_arguments.json",
    "script_arguments.json", "training_arguments.json", "training_plan.json",
}
PROGRESS_STEP = re.compile(r"\|\s*(\d+)/\d+\s*\[")
QAD_STEP = re.compile(
    r"\[epoch (\d+) \| step (\d+)/(\d+)\] loss=(\S+)\s+lr=(\S+)"
    r"\s+supervised_tokens_this_run=(\d+)\s+elapsed_s=(\S+)\s+step_s=(\S+)\s+eta_s=(\S+)"
)
TOKEN_PATTERN = re.compile(
    rb"-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----"
    rb"|\b(?:hf_[A-Za-z0-9]{25,}|gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{25,})\b"
)


def write_csv(path, rows, leading=()):
    if not rows:
        return
    fields = list(leading) + sorted({k for row in rows for k in row} - set(leading))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evidence_files(root):
    for directory, folders, files in os.walk(root):
        folders[:] = sorted(
            name for name in folders
            if name not in IGNORED_DIRS and not name.startswith(("code", "global_step"))
            and not (Path(directory) / name).is_symlink()
        )
        checkpoint = Path(directory).name.startswith("checkpoint-")
        if checkpoint:
            folders.clear()
        for name in sorted(files):
            path = Path(directory) / name
            event = "tfevents" in name
            if checkpoint and name not in CHECKPOINT_FILES and not event:
                continue
            if (event or path.suffix in {".log", ".out", ".err", ".csv", ".tsv"}
                    or name in EVIDENCE_JSON or name.endswith(("-paired.json", ".exit", ".sha256"))
                    or name in {"command.sh", "walltime.txt", "qat_resume_state.json"}
                    or name.startswith("same-weight-logprobs-rank")
                    or (name.startswith("summary") and path.suffix == ".json")
                    or (checkpoint and name == "latest")):
                if not path.is_symlink():
                    yield path, event


def read_steps(text):
    step = 0
    for line in text.splitlines():
        progress = PROGRESS_STEP.search(line)
        if progress:
            step = int(progress[1])
        elif step > 0 and line.lstrip().startswith("{'loss':"):
            try:
                row = ast.literal_eval(line.strip())
            except (ValueError, SyntaxError):
                continue  # Failed updates and partial lines remain in the raw archive.
            if "step_time" in row or "reward" in row:
                yield step, row


def read_qad_steps(text, source):
    for epoch, step, total, loss, lr, tokens, elapsed, step_seconds, eta in QAD_STEP.findall(text):
        yield {
            "source": source, "epoch": int(epoch), "step": int(step), "total_steps": int(total),
            "loss": float(loss), "learning_rate": float(lr), "supervised_tokens_this_run": int(tokens),
            "elapsed_s": float(elapsed), "step_s": float(step_seconds), "eta_s": float(eta),
        }


def raw_trace_summary(text, source):
    for line in text.splitlines():
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue  # A live snapshot may end partway through a line.
        row = {k: data.get(k) for k in ("optimizer_step", "row", "prompt_width", "rollout_batch_size")}
        row["source"] = source
        for key in ("train_raw", "position_aligned_raw"):
            gap = sorted(abs(a - b) for a, b in zip(data["rollout_raw"], data[key]))
            if gap:
                row["tokens"] = len(gap)
                row[f"{key}_mae"] = mean(gap)
                row[f"{key}_p95"] = gap[math.ceil(len(gap) * 0.95) - 1]
                row[f"{key}_p99"] = gap[math.ceil(len(gap) * 0.99) - 1]
        yield row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=Path("outputs/grpo"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--status", choices=("in-progress", "final"), required=True)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    if any(not (args.source_root / run).is_dir() for run in args.runs):
        parser.error("one or more experiment directories do not exist")
    args.output.mkdir(parents=True, exist_ok=False)
    captured_at = datetime.now().astimezone().isoformat()
    inventory, traces, qad_steps = [], [], []
    frozen = {"logprobs.csv": [], "reconstruction.csv": []}
    steps, states = defaultdict(dict), {}
    configurations = {}

    with tarfile.open(args.output / "raw-evidence.tar.gz", "w:gz") as archive:
        for run in args.runs:
            for path, event in evidence_files(args.source_root / run):
                source = path.relative_to(args.source_root).as_posix()
                contents = path.read_bytes()
                if not event and TOKEN_PATTERN.search(contents):
                    raise ValueError(f"Review potential credential in {source}")
                info = tarfile.TarInfo(source)
                info.size = len(contents)
                info.mtime = int(path.stat().st_mtime)
                archive.addfile(info, io.BytesIO(contents))
                inventory.append(dict(path=source, bytes=len(contents),
                                      sha256=hashlib.sha256(contents).hexdigest(), tensorboard=event))
                if event:
                    continue
                text = contents.decode("utf-8", errors="replace")
                if path.name.endswith("_arguments.json"):
                    try:
                        configurations[source] = json.loads(text)
                    except json.JSONDecodeError:
                        if args.status == "final":
                            raise
                elif path.name in frozen:
                    for row in csv.DictReader(io.StringIO(text)):
                        if None not in row and all(value is not None for value in row.values()):
                            frozen[path.name].append({"source": source, **row})
                elif path.name.startswith("same-weight-logprobs-rank"):
                    traces.extend(raw_trace_summary(text, source))
                elif path.name == "trainer_state.json":
                    try:
                        state = json.loads(text)
                    except json.JSONDecodeError:
                        if args.status == "final":
                            raise
                        continue
                    group = path.parent
                    if group.name.startswith("checkpoint-"):
                        group = group.parent
                    key = group.relative_to(args.source_root).as_posix()
                    if "global_step" in state and (key not in states or state["global_step"] > states[key][0]):
                        states[key] = (state["global_step"], source, state.get("log_history", []))
                elif re.fullmatch(r"train(?:-resume-to-\d+)?\.log", path.name) or (
                    path.name == "run.log" and (path.parent / "train").is_dir()
                ):
                    group = (path.parent / "train").relative_to(args.source_root).as_posix()
                    for step, row in read_steps(text):
                        steps[group][step] = dict(row, source=source)
                if path.name == "run.log":
                    qad_steps.extend(read_qad_steps(text, source))

    for group, (_, source, history) in states.items():
        for row in history:
            if "step" in row and "loss" in row:
                steps[group][row["step"]] = dict(row, source=source)

    curves, summary = [], []
    for group, values in sorted(steps.items()):
        if not values:
            continue
        rows = [dict(row, run=group, step=step) for step, row in sorted(values.items())]
        curves.extend(rows)
        last = rows[-5:]
        metrics = {}
        for key in ("loss", "reward", "grad_norm", "step_time", "frac_reward_zero_std", "completions/clipped_ratio"):
            numeric = [row[key] for row in last if key in row and math.isfinite(row[key])]
            if numeric:
                metrics[f"last5_{key}"] = mean(numeric)
        summary.append(dict(run=group, observed_steps=rows[-1]["step"], recorded_updates=len(rows),
                            checkpoint_step=states.get(group, (0,))[0], **metrics))

    write_csv(args.output / "raw-inventory.csv", inventory, ("path", "bytes", "sha256", "tensorboard"))
    write_csv(args.output / "grpo-step-metrics.csv", curves, ("run", "step", "source"))
    write_csv(args.output / "grpo-run-summary.csv", summary, ("run", "observed_steps", "checkpoint_step", "recorded_updates"))
    write_csv(args.output / "qad-step-metrics.csv", qad_steps, ("source", "step", "loss"))
    write_csv(args.output / "same-weight-logprob-summary.csv", traces, ("source", "optimizer_step", "row"))
    for name, rows in frozen.items():
        write_csv(args.output / ("frozen-" + name), rows, ("source",))
    (args.output / "run-configurations.json").write_text(json.dumps(configurations, ensure_ascii=False, indent=2) + "\n")
    manifest = dict(host=args.host, status=args.status, captured_at=captured_at, run_roots=args.runs,
                    raw_files=len(inventory), tensorboard_events=sum(row["tensorboard"] for row in inventory),
                    grpo_step_rows=len(curves), qad_step_rows=len(qad_steps), same_weight_rows=len(traces),
                    frozen_logprob_rows=len(frozen["logprobs.csv"]),
                    frozen_reconstruction_rows=len(frozen["reconstruction.csv"]))
    (args.output / "snapshot.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(manifest, ensure_ascii=False))
    with tarfile.open(args.output / "raw-evidence.tar.gz", "r:gz") as archive:
        for row in inventory:
            data = archive.extractfile(row["path"]).read()
            assert hashlib.sha256(data).hexdigest() == row["sha256"], row["path"]


if __name__ == "__main__":
    main()
