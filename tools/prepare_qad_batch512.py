"""Build an exact 100-update DeepMath QAD split without repeating prompts."""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SUFFIX = r" Please reason step by step, and put your final answer within \boxed{}."


def question_id(question):
    return hashlib.sha256(" ".join(question.split()).strip().lower().encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--all", action="store_true", help="Keep every eligible prompt for a full training pass.")
    args = parser.parse_args()
    excluded = set()
    for split in ("dev", "heldout"):
        for row in pq.read_table(args.reference / f"{split}.parquet", columns=["id", "prompt"]).to_pylist():
            prompt = row["prompt"]
            text = prompt if isinstance(prompt, str) else next(m["content"] for m in prompt if m["role"] == "user")
            if question_id(text) != row["id"]:
                raise ValueError(f"Reference ID mismatch in {split}: {row['id']}")
            excluded.add(question_id(text.removesuffix(SUFFIX)))
    data = {}
    shards = sorted(args.raw.glob("train-*-of-00010.parquet"))
    if len(shards) != 10:
        raise ValueError(f"Expected all ten DeepMath shards, got {len(shards)}.")
    for shard in shards:
        source = pq.ParquetFile(shard)
        for batch in source.iter_batches(columns=["question", "final_answer"]):
            for row in batch.to_pylist():
                question = row["question"]
                if not isinstance(question, str) or not question.strip() or row["final_answer"] is None:
                    continue
                key = question_id(question)
                if key not in excluded:
                    prompt = question + SUFFIX
                    data.setdefault(key, {"id": question_id(prompt), "prompt": [{"role": "user", "content": prompt}],
                                          "solution": str(row["final_answer"])})
        print(f"shard={shard.name} unique_eligible={len(data)}", flush=True)
    keys = sorted(data)
    random.Random(123).shuffle(keys)
    if not args.all:
        keys = keys[:51200]
    if not keys or (not args.all and len(keys) != 51200) or set(keys) & excluded:
        raise ValueError("Invalid training size or overlap with dev and heldout.")
    args.output.mkdir(parents=True, exist_ok=True)
    tmp = args.output / ".train.parquet.tmp"
    pq.write_table(pa.Table.from_pylist([data[key] for key in keys]), tmp)
    os.replace(tmp, args.output / "train.parquet")
    manifest = {"source": "zwhe99/DeepMath-103K", "seed": 123, "train_prompts": len(keys),
                "excluded_dev_heldout_prompts": len(excluded), "overlap": 0,
                "shards": [shard.name for shard in shards],
                "train_sha256": hashlib.sha256((args.output / "train.parquet").read_bytes()).hexdigest()}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
