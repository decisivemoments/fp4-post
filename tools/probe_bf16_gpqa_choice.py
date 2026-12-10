"""Measure BF16 GPQA option likelihoods with a fixed answer cue."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import torch

from eval_native_fixed_grpo import load_eval_model


LETTERS = "ABCD"


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    model, tokenizer = load_eval_model(args.model, args.checkpoint, "bf16", None)
    with args.reviews.open() as handle:
        rows = sorted(map(json.loads, handle), key=lambda row: row["index"])
    if len(rows) != 198 or {row["index"] for row in rows} != set(range(198)):
        raise ValueError("Expected the complete GPQA-Diamond question set")
    answer_ids = [tokenizer.encode(f" {letter}", add_special_tokens=False) for letter in LETTERS]
    if any(len(ids) != 1 for ids in answer_ids):
        raise ValueError("Every space-prefixed option must encode as one token")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    started = perf_counter()
    with args.output.open("w") as output:
        for start in range(0, len(rows), args.batch):
            batch = rows[start:start + args.batch]
            messages = [[dict(role=m["role"], content=m["content"]) for m in row["messages"]
                         if m["role"] != "assistant"] for row in batch]
            chats = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer([chat + "ANSWER:" for chat in chats], padding=True, return_tensors="pt",
                               add_special_tokens=False).to("cuda")
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits
            option_logits = logits[:, -1, [ids[0] for ids in answer_ids]]
            for row, logits in zip(batch, option_logits.float().cpu(), strict=True):
                [target] = row["target"]
                if target not in LETTERS:
                    raise ValueError(f"Unexpected GPQA option at question {row['index']}: {target}")
                choice = LETTERS[int(logits.argmax())]
                counts[choice] += 1
                counts["correct"] += choice == target
                output.write(json.dumps(dict(index=row["index"], target=target, prediction=choice,
                                             logits=dict(zip(LETTERS, logits.tolist(), strict=True)))) + "\n")
            output.flush()
            print(f"{start + len(batch)}/{len(rows)} questions, elapsed {perf_counter() - started:.1f}s",
                  flush=True)
    print(json.dumps(dict(counts)), flush=True)


if __name__ == "__main__":
    main()
