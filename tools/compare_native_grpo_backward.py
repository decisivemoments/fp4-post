"""Compare backward precision on frozen G8 samples with the same Native FP4 forward."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from time import perf_counter
from types import MethodType

import pyarrow.parquet as pq
import torch
from trl.trainer.utils import selective_log_softmax

from eval_native_fixed_grpo import load_eval_model


def read_batches(records, shard, batches):
    groups = defaultdict(list)
    with records.open() as handle:
        for row in map(json.loads, handle):
            groups[row["prompt_id"]].append(row)
    table = pq.read_table(shard, columns=["prompt"])
    mixed = []
    for prompt_id, rows in groups.items():
        rows.sort(key=lambda r: r["generation"])
        if [row["generation"] for row in rows] != list(range(8)):
            raise ValueError(f"Expected eight generations for prompt {prompt_id}")
        rewards = {row["reward"] for row in rows}
        if rewards == {0, 1}:
            mixed.append((table["prompt"][prompt_id].as_py(), rows))
    if len(mixed) < batches * 4:
        raise ValueError(f"Only {len(mixed)} informative groups")
    for offset in range(0, batches * 4, 4):
        yield mixed[offset:offset + 4]


def encode(groups, tokenizer):
    prompts = [prompt for prompt, rows in groups for _ in rows]
    rows = [row for _, samples in groups for row in samples]
    batch = tokenizer.apply_chat_template(
        prompts, tokenize=True, return_dict=True, return_tensors="pt",
        padding=True, add_generation_prompt=True,
    ).to("cuda")
    responses = [torch.tensor(row["token_ids"], device="cuda") for row in rows]
    ids = torch.nn.utils.rnn.pad_sequence(responses, batch_first=True, padding_value=tokenizer.pad_token_id)
    length = torch.tensor([len(response) for response in responses], device="cuda")
    mask = torch.arange(ids.shape[1], device="cuda")[None, :] < length[:, None]
    rewards = torch.tensor([row["reward"] for row in rows], dtype=torch.float32, device="cuda").reshape(-1, 8)
    advantages = (rewards - rewards.mean(1, keepdim=True)) / (rewards.std(1, keepdim=True) + 1e-4)
    return batch, ids, mask, advantages.flatten(), [rows[0]["prompt_id"] for _, rows in groups]


def backward(model, batch, ids, mask, advantages, mode, seed):
    overrides = []
    for module in model.modules():
        if getattr(module, "native_fp4", False) and hasattr(module, "native_bf16_backward"):
            module.native_bf16_backward = mode == "bf16"
            if mode == "dense":
                overrides.append(module)
                module.forward = MethodType(dense_projection, module)
    model.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    width = ids.shape[1]
    try:
        logits = model(
            input_ids=torch.cat((batch.input_ids, ids), dim=1),
            attention_mask=torch.cat((batch.attention_mask, mask), dim=1),
            use_cache=False, logits_to_keep=width + 1,
        ).logits[:, :-1, :]
        logps = selective_log_softmax(logits, ids)
        # At ratio 1, the on-policy token-level DAPO gradient uses detached old logps.
        loss = -(torch.exp(logps - logps.detach()) * advantages[:, None] * mask).sum() / mask.sum()
        loss.backward()
    finally:
        for module in overrides:
            del module.forward
    gradients = {name: param.grad.detach().cpu() for name, param in model.named_parameters() if param.grad is not None}
    model.zero_grad(set_to_none=True)
    return loss.item(), logps.detach().cpu(), gradients


def dense_projection(module, activation, **kwargs):
    bias = module.bias.to(torch.bfloat16) if module.bias is not None else None
    return torch.nn.functional.linear(activation.to(torch.bfloat16), module.weight.to(torch.bfloat16), bias)


def compare(left, right):
    if left.keys() != right.keys():
        raise ValueError("Different parameters received gradients")
    values = []
    for name in left:
        x, y = left[name].float().flatten(), right[name].float().flatten()
        xx, yy, xy = (torch.dot(a, b).item() for a, b in ((x, x), (y, y), (x, y)))
        if not all(map(math.isfinite, (xx, yy, xy))):
            raise FloatingPointError(f"Nonfinite gradient at {name}")
        values.append(dict(parameter=name, left_sq=xx, right_sq=yy, dot=xy))
    xx, yy, xy = (sum(row[key] for row in values) for key in ("left_sq", "right_sq", "dot"))
    return dict(left_norm=math.sqrt(xx), right_norm=math.sqrt(yy), cosine=xy / math.sqrt(xx * yy),
                parameters=values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "checkpoint", "records", "shard", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=3)
    args = parser.parse_args()
    started = perf_counter()
    model, tokenizer = load_eval_model(args.model, args.checkpoint, "moving_mean_64_w_svd", None)
    model.train()
    model.gradient_checkpointing_enable()
    active = [m for m in model.modules() if getattr(m, "native_fp4", False) and hasattr(m, "native_bf16_backward")]
    if not active:
        raise RuntimeError("No Native FP4 projections with switchable backward found")
    print(f"Loaded {args.checkpoint} with {len(active)} switchable projections", flush=True)
    with args.output.open("x") as output:
        for index, groups in enumerate(read_batches(args.records, args.shard, args.batches), 1):
            batch, ids, mask, advantages, prompts = encode(groups, tokenizer)
            base_loss, base_logps, base_grad = backward(model, batch, ids, mask, advantages, "fp4", 42)
            for variant, seed in (("fp4", 43), ("bf16", 42), ("dense", 42)):
                loss, logps, grad = backward(model, batch, ids, mask, advantages, variant, seed)
                if variant != "dense":
                    torch.testing.assert_close(logps, base_logps, atol=0, rtol=0)
                stats = compare(base_grad, grad)
                del grad
                logp_mae = (logps.float() - base_logps.float()).abs()[mask.cpu()].mean().item()
                row = dict(batch=index, prompts=prompts, tokens=int(mask.sum()), variant=variant,
                           loss=loss, baseline_loss=base_loss, logp_mae=logp_mae, **stats)
                output.write(json.dumps(row, allow_nan=False) + "\n")
                output.flush()
                print(f"batch={index}/{args.batches} variant={variant} tokens={row['tokens']} "
                      f"fp4_norm={stats['left_norm']:.6g} other_norm={stats['right_norm']:.6g} "
                      f"cosine={stats['cosine']:.5f} logp_mae={logp_mae:.5f} "
                      f"elapsed={perf_counter() - started:.1f}s", flush=True)
            del base_grad


if __name__ == "__main__":
    main()
