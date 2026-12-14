"""Run the thesis downstream panel with EvalScope and the selected inference forward."""

import argparse
import csv
import json
from importlib.metadata import version
from pathlib import Path
from threading import RLock

from evalscope.api.model import ModelAPI
from evalscope.config import TaskConfig
from evalscope.models.modelscope import ModelScopeAPI
from evalscope.run import run_task

from eval_native_fixed_grpo import load_eval_model
from rollout_cuda_graph import generate_with_cuda_graph


DATASETS = ("aime24", "aime25", "amc", "math_500", "gpqa_diamond")


def score_rows(name, payload, source, limit):
    execution = payload["execution_summary"]
    metric = next((metric for metric in payload["metrics"]
                   if metric["identity"] == payload["primary_metric_identity"]), None)
    expected = sum(file["rows"] for file in source["files"].values())
    if (metric is None or execution["incomplete"] or execution["errored"]
            or (limit is None and metric["num"] != expected)):
        raise RuntimeError(f"Incomplete {name}: {execution}")
    scores = [("all", metric)]
    scores.extend((subset["name"], subset) for category in metric["categories"]
                  for subset in category["subsets"] if not subset["is_aggregate"])
    return [dict(dataset=name, subset=subset, questions=score["num"],
                 correct=score["num_correct"], accuracy=score["score"]) for subset, score in scores]


def previous_results(output, metadata, datasets):
    rows = {}
    paths = {}
    identity = ("model", "checkpoint", "mode", "calibration", "batch", "limit", "evalscope_version")
    for candidate in sorted(output.parent.glob("attempt.*/native-eval.json"), reverse=True):
        if candidate.parent == output:
            continue
        old = json.loads(candidate.read_text())
        if any(old.get(key) != metadata[key] for key in identity):
            continue
        for name in metadata["datasets"]:
            if name in rows or old.get("dataset_sources", {}).get(name) != datasets[name]:
                continue
            for report in candidate.parent.glob(f"reports/*/{name}.json"):
                try:
                    rows[name] = score_rows(name, json.loads(report.read_text()), datasets[name], metadata["limit"])
                except (RuntimeError, json.JSONDecodeError):
                    continue
                paths[name] = str(report)
                break
    return rows, paths


class LockedTokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.lock = RLock()

    def __call__(self, *args, **kwargs):
        with self.lock:
            return self.tokenizer(*args, **kwargs)

    def __getattr__(self, name):
        value = getattr(self.tokenizer, name)
        if name not in ("apply_chat_template", "decode", "batch_decode"):
            return value

        def tokenize(*args, **kwargs):
            with self.lock:
                return value(*args, **kwargs)

        return tokenize


class NativeEvalModel(ModelScopeAPI):
    def __init__(self, model, tokenizer, name):
        ModelAPI.__init__(self, model_name=name)
        self.model = model
        self.tokenizer = LockedTokenizer(tokenizer)
        self.device = "cuda"
        self.chat_template = None
        self.tokenizer_call_args = {}
        self.enable_thinking = None
        generate = model.generate
        model.generate = lambda *args, **kwargs: generate_with_cuda_graph(model, generate, *args, **kwargs)


def main(choices=("bf16", "direct", "dynamic_local_mean_16", "fixed_mean_bias16")):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--mode", choices=choices, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--datasets", choices=DATASETS, nargs="+", default=DATASETS)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--dataset-cache", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.mode == "fixed_mean_bias16" and args.calibration is None:
        parser.error("--calibration is required with fixed_mean_bias16")

    datasets = json.loads(args.dataset_manifest.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    metadata.update(evalscope_version=version("evalscope"), dataset_sources=datasets,
                    precision="BF16" if args.mode == "bf16" else "Native NVFP4 W4A4 with BF16 model weights")
    (args.output / "native-eval.json").write_text(json.dumps(metadata, indent=2) + "\n")

    results, reused = previous_results(args.output, metadata, datasets)
    (args.output / "reused-reports.json").write_text(json.dumps(reused, indent=2) + "\n")
    pending = [name for name in args.datasets if name not in results]
    print(f"Reusing {list(reused)}. Pending {pending}.", flush=True)
    if pending:
        model, tokenizer = load_eval_model(args.model, args.checkpoint, args.mode, args.calibration)
        adapter = NativeEvalModel(model, tokenizer, f"{args.model.name}-{args.mode}")
        dataset_cache = {"dataset_dir": str(args.dataset_cache)} if args.dataset_cache is not None else {}
        config = TaskConfig(
            model=adapter,
            model_args=dict(precision="bfloat16"),
            datasets=pending,
            dataset_hub="Local",
            dataset_args={name: datasets[name]["args"] for name in pending},
            eval_batch_size=args.batch,
            generation_config=dict(do_sample=False, temperature=0, top_k=0, top_p=1.0, max_tokens=2048),
            work_dir=str(args.output),
            no_timestamp=True,
            limit=args.limit,
            **dataset_cache,
        )
        report = run_task(config)
        missing = set(pending).difference(report)
        if missing:
            raise RuntimeError(f"Missing EvalScope reports: {sorted(missing)}")
        for name in pending:
            results[name] = score_rows(name, report[name].model_dump(), datasets[name], args.limit)
    rows = [row for name in args.datasets for row in results[name]]
    with (args.output / "accuracy.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
