"""Prepare and evaluate paired DeepMath rollout panels on PPU or CUDA."""

import argparse
import hashlib
import json
import os
import random
import statistics
import time
from pathlib import Path


def prepare(source, output):
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = {}
    for row in pq.read_table(source).to_pylist():
        prompt = row["prompt"]
        question = prompt if isinstance(prompt, str) else next(
            m["content"] for m in prompt if m["role"] == "user"
        )
        question = " ".join(question.split()).strip().lower()
        key = hashlib.sha256(question.encode()).hexdigest()
        rows.setdefault(key, dict(id=key, prompt=prompt, solution=row["solution"]))
    order = sorted(rows)
    random.Random(123).shuffle(order)
    assert len(order) >= 9216, f"Only {len(order)} unique prompts"
    output.mkdir(parents=True, exist_ok=True)
    partitions = {"train": order[:8192], "dev": order[8192:8704], "heldout": order[8704:9216]}
    for name, ids in partitions.items():
        pq.write_table(pa.Table.from_pylist([rows[key] for key in ids]), output / f"{name}.parquet")
    (output / "manifest.json").write_text(json.dumps(dict(
        source=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        shuffle_seed=123, unique=len(order), counts={k: len(v) for k, v in partitions.items()},
    ), indent=2) + "\n")


def normalized_gold(answer, parse):
    if not isinstance(answer, str):
        return answer
    stripped = answer.strip()
    if not stripped or stripped.lower() in {"true", "false", "yes", "no"}:
        return stripped
    wrapped = "$" + stripped + "$"
    if not stripped.startswith(("$", r"\(", r"\[", r"\boxed")) and parse(wrapped):
        return wrapped
    return stripped


def load_evaluation_model(model_path, mode, checkpoint=None):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM
    from transformers.modeling_utils import load_sharded_checkpoint
    from grpo import MetisArgs, replace_model_with_metis

    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
    )
    if mode != "bf16":
        split_weights = mode == "svd_mean_qdq"
        model = replace_model_with_metis(model, MetisArgs(
            native_fp4=False, enable_forward_svd=split_weights, forward_svd_rank=64 if split_weights else 0,
            enable_activation_svd=mode != "direct_qdq", enable_backward_svd=False, cache_quantized_weight=True,
        ))
    if checkpoint:
        single = checkpoint / "model.safetensors"
        if single.is_file():
            incompatible = model.load_state_dict(load_file(single), strict=False)
        else:
            incompatible = load_sharded_checkpoint(model, checkpoint, strict=False, prefer_safe=True)
        tied = model.get_input_embeddings().weight is model.get_output_embeddings().weight
        missing = set(incompatible.missing_keys)
        if tied:
            missing.discard("lm_head.weight")
        if missing or incompatible.unexpected_keys:
            raise ValueError(f"Checkpoint mismatch: missing={sorted(missing)}, unexpected={incompatible.unexpected_keys}")
    if mode == "svd_mean_qdq":
        from Metis.Metis import BitLinear

        for layer in model.modules():
            if isinstance(layer, BitLinear) and layer.is_svd_quant:
                # Generation runs without the BF16 autocast used during QAD training.
                layer.ulinear.to(dtype=layer.compute_dtype)
    return model.cuda().eval()


def encode_prompts(tokenizer, rows, device):
    from qat_distill import format_plain_prompt

    prompts = [row["prompt"] for row in rows]
    if isinstance(prompts[0], list):
        if tokenizer.chat_template:
            prompts = tokenizer.apply_chat_template(prompts, tokenize=False, add_generation_prompt=True)
        else:
            prompts = [format_plain_prompt(messages) for messages in prompts]
    return tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to(device)


def reset_mean_cache(layers):
    for layer in layers:
        layer.mean_cache.clear()
        if layer.activation_group is not None:
            layer.activation_group["mean_cache"].clear()


def evaluate(args):
    import pyarrow.parquet as pq
    import torch
    from math_verify import parse
    from transformers import AutoTokenizer, GenerationConfig
    from grpo import custom_accuracy_reward
    from Metis.Metis import BitLinear
    from rollout_repair_rules import response_signals

    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(rank)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = pq.read_table(args.data).to_pylist()[:args.limit]
    my_rows = rows[rank::world]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = load_evaluation_model(args.model, args.mode, args.checkpoint)
    mean_layers = [layer for layer in model.modules() if isinstance(layer, BitLinear)] if args.mode in (
        "mean_qdq", "svd_mean_qdq",
    ) else []
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    config = GenerationConfig(
        max_new_tokens=args.max_new_tokens, do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
        num_return_sequences=args.generations, pad_token_id=tokenizer.pad_token_id, eos_token_id=eos,
    )
    torch.manual_seed(args.seed + rank)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    print(f"rank={rank} ready mode={args.mode} prompts={len(my_rows)}", flush=True)
    with (args.output / f"rank-{rank}.jsonl").open("w") as handle, torch.no_grad():
        for batch_start in range(0, len(my_rows), args.batch):
            reset_mean_cache(mean_layers)
            batch = my_rows[batch_start:batch_start + args.batch]
            encoded = encode_prompts(tokenizer, batch, model.device)
            sequences = model.generate(**encoded, generation_config=config)
            tokens = sequences[:, encoded.input_ids.shape[1]:].tolist()
            contents = []
            for sequence in tokens:
                eos_position = next((i for i, token in enumerate(sequence) if token in eos_ids), len(sequence))
                end = min(eos_position + 1, len(sequence))
                contents.append((tokenizer.decode(sequence[:end], skip_special_tokens=True), end, eos_position < len(sequence)))
            gold = [normalized_gold(row["solution"], parse) for row in batch]
            rewards = custom_accuracy_reward(
                [[{"content": text}] for text, _, _ in contents],
                [answer for answer in gold for _ in range(args.generations)],
            )
            for i, ((text, length, stopped), reward) in enumerate(zip(contents, rewards, strict=True)):
                row = batch[i // args.generations]
                result = dict(id=row["id"], sample=i % args.generations, text=text, length=length,
                              finish_reason="eos" if stopped else "length", reward=reward)
                signals = response_signals(result)
                result.update({key: signals[key] for key in ("token_loop", "tail_loop", "repeated_line", "garbled", "answer_marker")})
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            done = batch_start + len(batch)
            elapsed = time.monotonic() - start
            print(f"rank={rank} prompts={done}/{len(my_rows)} elapsed_s={elapsed:.1f} "
                  f"eta_s={elapsed * (len(my_rows)-done)/done:.1f}", flush=True)
    (args.output / f"timing-rank-{rank}.json").write_text(json.dumps(dict(
        elapsed_s=time.monotonic() - start, peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )) + "\n")


def summarize(output, prompts, generations):
    rows = []
    for path in sorted(output.glob("rank-*.jsonl")):
        with path.open(encoding="utf-8", newline="\n") as handle:
            rows.extend(json.loads(line) for line in handle)
    groups = {}
    for row in rows:
        group = groups.setdefault(row["id"], {})
        assert row["sample"] not in group
        group[row["sample"]] = bool(row["reward"])
    assert len(groups) == prompts and all(len(group) == generations for group in groups.values())
    summary = dict(
        prompts=prompts, completions=len(rows), correct=sum(bool(row["reward"]) for row in rows),
        effective_groups=sum(any(g.values()) and not all(g.values()) for g in groups.values()),
        all_wrong_groups=sum(not any(g.values()) for g in groups.values()),
        all_correct_groups=sum(all(g.values()) for g in groups.values()),
        total_tokens=sum(row["length"] for row in rows),
        median_tokens=statistics.median(row["length"] for row in rows),
        capped=sum(row["finish_reason"] == "length" for row in rows),
        capped_without_answer=sum(row["finish_reason"] == "length" and not row["answer_marker"] for row in rows),
        repeated=sum(row["token_loop"] or row["tail_loop"] or row["repeated_line"] for row in rows),
        garbled=sum(row["garbled"] for row in rows),
    )
    timings = [json.loads(path.read_text()) for path in output.glob("timing-rank-*.json")]
    summary["max_rank_eval_s"] = max(row["elapsed_s"] for row in timings)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("source", type=Path)
    prep.add_argument("output", type=Path)
    run = commands.add_parser("eval")
    run.add_argument("--model", required=True)
    run.add_argument("--data", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--mode", choices=("bf16", "direct_qdq", "mean_qdq", "svd_mean_qdq"), required=True)
    run.add_argument("--checkpoint", type=Path)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--limit", type=int, default=128)
    run.add_argument("--batch", type=int, default=16)
    run.add_argument("--generations", type=int, default=4)
    run.add_argument("--max-new-tokens", type=int, default=1024)
    summary = commands.add_parser("summarize")
    summary.add_argument("output", type=Path)
    summary.add_argument("prompts", type=int)
    summary.add_argument("generations", type=int)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source, args.output)
    elif args.command == "eval":
        evaluate(args)
    else:
        summarize(args.output, args.prompts, args.generations)


if __name__ == "__main__":
    main()
