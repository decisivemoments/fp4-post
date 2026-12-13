"""Score the same BF16 teacher trajectory with whole-sequence and cached student forwards."""

import argparse
import json
import os
import time
from pathlib import Path

from eval_qad_rollout import encode_prompts, load_evaluation_model, reset_mean_cache


METRICS = ("top100_kl", "full_vocab_kl", "student_top100_mass")


def token_metrics(teacher_logits, student_logits):
    import torch
    from torch.nn.functional import log_softmax

    teacher_logits = teacher_logits.float()
    student_logits = student_logits.float()
    teacher_top, indices = teacher_logits.topk(100, dim=-1)
    student_top = student_logits.gather(-1, indices)
    teacher_top_logp = log_softmax(teacher_top, dim=-1)
    student_top_logp = log_softmax(student_top, dim=-1)
    top_kl = (teacher_top_logp.exp() * (teacher_top_logp - student_top_logp)).sum(dim=-1)

    teacher_logp = log_softmax(teacher_logits, dim=-1)
    student_logp = log_softmax(student_logits, dim=-1)
    full_kl = (teacher_logp.exp() * (teacher_logp - student_logp)).sum(dim=-1)
    mass = student_logp.gather(-1, indices).exp().sum(dim=-1)
    return torch.stack((top_kl, full_kl, mass), dim=-1)


def evaluate(args):
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoTokenizer

    from Metis.Metis import BitLinear

    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    rows = pq.read_table(args.data).to_pylist()[:args.prompts][rank::world]
    if world != 8 or len(rows) != args.prompts // world or len(rows) % args.batch:
        raise ValueError("Replay requires eight ranks with complete, original teacher-cache batches.")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    teacher = load_evaluation_model(args.model, "bf16")
    student = load_evaluation_model(args.model, args.mode, args.checkpoint)
    layers = [layer for layer in student.modules() if isinstance(layer, BitLinear)]
    device = teacher.device
    start = time.monotonic()
    print(f"rank={rank} mode={args.mode} ready prompts={len(rows)}", flush=True)
    with (args.output / f"rank-{rank}.jsonl").open("w", encoding="utf-8") as handle, torch.no_grad():
        for offset in range(0, len(rows), args.batch):
            batch_start = time.monotonic()
            batch = rows[offset:offset + args.batch]
            encoded = encode_prompts(tokenizer, batch, device)
            path = args.teacher_cache / f"rank-{rank}-batch-{offset}.pt"
            prompt, response, mask = torch.load(path, map_location=device, weights_only=True)
            if not torch.equal(prompt, encoded.input_ids) or response.shape != mask.shape:
                raise ValueError(f"Teacher cache tensor mismatch: {path}")
            counts = mask[:, :args.max_answer_tokens].sum(dim=1).tolist()
            width = int(max(counts))
            if not width or min(counts) <= 0:
                raise ValueError(f"Empty teacher response in {path}")
            response = response[:, :width]
            mask = mask[:, :width]
            ids = torch.cat((prompt, response), dim=1)
            attention = torch.cat((encoded.attention_mask, mask), dim=1)
            positions = attention.long().cumsum(-1) - 1
            positions.masked_fill_(attention == 0, 1)
            prompt_width = prompt.shape[1]
            prediction = slice(prompt_width - 1, prompt_width + width - 1)
            common = dict(input_ids=ids, attention_mask=attention, position_ids=positions, use_cache=False)
            teacher_logits = teacher(**common).logits[:, prediction]
            reset_mean_cache(layers)
            full = student(**common).logits[:, prediction]
            full_scores = torch.cat([
                token_metrics(teacher_logits[:, i:i + 32], full[:, i:i + 32])
                for i in range(0, width, 32)
            ], dim=1)
            del full

            reset_mean_cache(layers)
            cached_start = time.monotonic()
            result = student(
                input_ids=prompt, attention_mask=attention[:, :prompt_width],
                position_ids=positions[:, :prompt_width], use_cache=True, logits_to_keep=1,
            )
            cached_scores = [token_metrics(teacher_logits[:, 0], result.logits[:, -1])]
            for step in range(1, width):
                end = prompt_width + step
                result = student(
                    input_ids=ids[:, end - 1:end], attention_mask=attention[:, :end],
                    position_ids=positions[:, end - 1:end], past_key_values=result.past_key_values,
                    use_cache=True, logits_to_keep=1,
                )
                cached_scores.append(token_metrics(teacher_logits[:, step], result.logits[:, -1]))
                if step % 256 == 0:
                    print(f"rank={rank} batch={offset} decode={step}/{width} elapsed_s={time.monotonic()-cached_start:.1f}", flush=True)
            cached_scores = torch.stack(cached_scores, dim=1)
            for index, row in enumerate(batch):
                tokens = int(counts[index])
                scores = {}
                for mode, values in (("whole", full_scores), ("cached", cached_scores)):
                    totals = values[index, :tokens].sum(dim=0)
                    if not torch.isfinite(totals).all().item():
                        raise FloatingPointError(f"Nonfinite replay scores for {row['id']} in {mode}.")
                    scores[mode] = dict(zip(METRICS, totals.tolist(), strict=True))
                handle.write(json.dumps({"id": row["id"], "tokens": tokens, "sums": scores}) + "\n")
            handle.flush()
            elapsed = time.monotonic() - start
            done = offset + len(batch)
            print(
                f"rank={rank} prompts={done}/{len(rows)} decode_steps={width} "
                f"batch_s={time.monotonic()-batch_start:.1f} elapsed_s={elapsed:.1f} "
                f"eta_s={elapsed*(len(rows)-done)/done:.1f}", flush=True,
            )
            del result, teacher_logits, full_scores, cached_scores


def summarize(output, prompts):
    rows = []
    for path in sorted(output.glob("rank-*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle)
    if len(rows) != prompts or len({row["id"] for row in rows}) != prompts:
        raise ValueError(f"Expected {prompts} unique prompts, received {len(rows)}.")
    tokens = sum(row["tokens"] for row in rows)
    summary = {"prompts": prompts, "teacher_response_tokens": tokens}
    for mode in ("whole", "cached"):
        summary[mode] = {
            metric: sum(row["sums"][mode][metric] for row in rows) / tokens for metric in METRICS
        }
    summary["cached_minus_whole"] = {key: summary["cached"][key] - summary["whole"][key] for key in METRICS}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("eval")
    for flag in ("data", "teacher-cache", "checkpoint", "output"):
        run.add_argument("--" + flag, type=Path, required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--mode", choices=("direct_qdq", "svd_mean_qdq"), required=True)
    run.add_argument("--prompts", type=int, required=True)
    run.add_argument("--batch", type=int, default=2)
    run.add_argument("--max-answer-tokens", type=int, default=1024)
    summary = sub.add_parser("summarize")
    summary.add_argument("output", type=Path)
    summary.add_argument("prompts", type=int)
    args = parser.parse_args()
    if args.command == "eval":
        evaluate(args)
    else:
        summarize(args.output, args.prompts)


if __name__ == "__main__":
    main()
