"""Score shared held-out BF16 teacher trajectories with full-vocabulary forward KL."""

import argparse
import json
import os
import time
from pathlib import Path

from eval_qad_rollout import encode_prompts, load_evaluation_model


def evaluate(args):
    import pyarrow.parquet as pq
    import torch
    from torch.nn.functional import log_softmax
    from transformers import AutoTokenizer, GenerationConfig

    from qat_distill import teacher_generate

    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(rank)
    torch.manual_seed(args.seed + rank)
    rows = pq.read_table(args.data).to_pylist()[:args.limit][rank::world]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    teacher = load_evaluation_model(args.model, "bf16")
    students = {} if args.skip_original else {"original": load_evaluation_model(args.model, "direct_qdq")}
    for item in args.checkpoint:
        name, path = item.split("=", 1)
        students[name] = load_evaluation_model(args.model, "direct_qdq", Path(path))
    for item in args.student_model:
        name, path = item.split("=", 1)
        students[name] = load_evaluation_model(path, "direct_qdq")
    config = GenerationConfig(
        max_new_tokens=args.max_new_tokens, do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=teacher.generation_config.eos_token_id,
    )
    graph = {"replays": 0, "disabled": False, "failure": None}
    args.output.mkdir(parents=True, exist_ok=True)
    if args.teacher_cache:
        args.teacher_cache.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with (args.output / f"rank-{rank}.jsonl").open("w") as handle, torch.no_grad():
        for offset in range(0, len(rows), args.batch):
            batch = rows[offset:offset + args.batch]
            encoded = encode_prompts(tokenizer, batch, teacher.device)
            cache = args.teacher_cache / f"rank-{rank}-batch-{offset}.pt" if args.teacher_cache else None
            if cache is not None and cache.is_file():
                prompt_ids, response_ids, response_mask = (t.to(teacher.device) for t in torch.load(cache, weights_only=True))
                if not torch.equal(prompt_ids, encoded.input_ids):
                    raise ValueError(f"Held-out teacher cache prompt mismatch: {cache}")
            else:
                prompt_ids, response_ids, response_mask = teacher_generate(
                    teacher, encoded.input_ids, encoded.attention_mask, 1, config, graph,
                )
                if cache is not None:
                    temporary = cache.with_suffix(".tmp")
                    torch.save(tuple(t.cpu() for t in (prompt_ids, response_ids, response_mask)), temporary)
                    temporary.replace(cache)
            if graph["failure"] is not None:
                print(f"rank={rank} teacher Graph fallback: {graph['failure']}", flush=True)
                graph["failure"] = None
            ids = torch.cat((prompt_ids, response_ids), dim=1)
            attention_mask = torch.cat((encoded.attention_mask, response_mask), dim=1)
            width = response_ids.size(1)
            teacher_logits = teacher(input_ids=ids, attention_mask=attention_mask, use_cache=False).logits
            teacher_logits = teacher_logits[:, -width - 1:-1]
            counts = response_mask.sum(dim=1).tolist()
            scores = {name: [] for name in students}
            for name, student in students.items():
                logits = student(input_ids=ids, attention_mask=attention_mask, use_cache=False).logits
                logits = logits[:, -width - 1:-1]
                for i, count in enumerate(counts):
                    total = torch.zeros((), device=ids.device)
                    for left in range(0, count, 64):
                        right = min(count, left + 64)
                        teacher_logp = log_softmax(teacher_logits[i, left:right].float(), dim=-1)
                        student_logp = log_softmax(logits[i, left:right].float(), dim=-1)
                        total += (teacher_logp.exp() * (teacher_logp - student_logp)).sum()
                    scores[name].append(total.item())
                del logits
            del teacher_logits
            for i, row in enumerate(batch):
                record = dict(id=row["id"], teacher_response_ids=response_ids[i, :counts[i]].tolist(),
                              tokens=counts[i], kl_sum={name: values[i] for name, values in scores.items()})
                handle.write(json.dumps(record) + "\n")
            handle.flush()
            done = offset + len(batch)
            elapsed = time.monotonic() - start
            print(f"rank={rank} KL prompts={done}/{len(rows)} elapsed_s={elapsed:.1f} "
                  f"eta_s={elapsed * (len(rows) - done) / done:.1f}", flush=True)


def summarize(output, prompts):
    rows = [json.loads(line) for path in sorted(output.glob("rank-*.jsonl"))
            for line in path.read_text().splitlines()]
    if len(rows) != prompts or len({row["id"] for row in rows}) != prompts:
        raise ValueError(f"Expected {prompts} unique held-out rows, got {len(rows)} rows.")
    tokens = sum(row["tokens"] for row in rows)
    models = {name: sum(row["kl_sum"][name] for row in rows) / tokens for name in rows[0]["kl_sum"]}
    summary = dict(prompts=prompts, teacher_response_tokens=tokens, forward_kl=models)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("eval")
    run.add_argument("--model", required=True)
    run.add_argument("--data", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--checkpoint", action="append", default=[])
    run.add_argument("--student-model", action="append", default=[])
    run.add_argument("--skip-original", action="store_true")
    run.add_argument("--teacher-cache", type=Path)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--limit", type=int, default=512)
    run.add_argument("--batch", type=int, default=2)
    run.add_argument("--max-new-tokens", type=int, default=2048)
    summary = commands.add_parser("summarize")
    summary.add_argument("output", type=Path)
    summary.add_argument("prompts", type=int)
    args = parser.parse_args()
    if args.command == "eval":
        evaluate(args)
    else:
        summarize(args.output, args.prompts)


if __name__ == "__main__":
    main()
