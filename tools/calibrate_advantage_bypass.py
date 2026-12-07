"""Calibrate fixed-budget activation bypass masks on independent BF16 rollouts."""

import argparse
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from grpo import custom_accuracy_reward
from Metis.Metis import native_fp4
from rollout_cuda_graph import generate_with_cuda_graph
from study_fp4_scale_mean import layers


def calibration_questions(shard, metadata, count):
    table = pq.read_table(shard, columns=["prompt", "solution"])
    source = pq.read_table(metadata, columns=["question", "difficulty"])
    if len(source) != len(table):
        raise ValueError("The calibration shard and difficulty metadata have different row counts.")
    difficulty = source["difficulty"].to_pylist()
    easy = [i for i, level in enumerate(difficulty) if level is not None and level <= 2.5]
    medium = [i for i, level in enumerate(difficulty) if level is not None and 2.5 < level <= 3.5]
    rng = random.Random(143)
    indices = rng.sample(easy, count // 3) + rng.sample(medium, count - count // 3)
    rng.shuffle(indices)
    rows = []
    for i in indices:
        prompt = table["prompt"][i].as_py()
        if not any(message["content"].startswith(source["question"][i].as_py()) for message in prompt):
            raise ValueError(f"Calibration metadata is not aligned at row {i}")
        rows.append((i, prompt, table["solution"][i].as_py()))
    return rows


@torch.no_grad()
def sample_groups(model, tokenizer, questions, args):
    config = GenerationConfig(pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                              max_new_tokens=args.max_new_tokens, do_sample=True, temperature=1.0,
                              top_k=0, top_p=1.0, use_cache=True)
    groups = []
    with (args.output / "bf16-rollouts.jsonl").open("w") as trace:
        for start in range(0, len(questions), args.batch):
            batch = questions[start:start + args.batch]
            prompts = [prompt for _, prompt, _ in batch for _ in range(args.generations)]
            inputs = tokenizer.apply_chat_template(prompts, tokenize=True, return_dict=True, return_tensors="pt",
                                                   padding=True, add_generation_prompt=True).to("cuda")
            generated = generate_with_cuda_graph(model, model.generate, **inputs, generation_config=config)
            completion = generated[:, inputs.input_ids.shape[1]:]
            valid = completion.eq(tokenizer.eos_token_id)
            valid = valid.cumsum(dim=1).eq(valid.long())
            answers = [row[keep].tolist() for row, keep in zip(completion, valid, strict=True)]
            texts = tokenizer.batch_decode(answers, skip_special_tokens=True)
            rewards = custom_accuracy_reward(
                [[{"role": "assistant", "content": text}] for text in texts],
                [solution for _, _, solution in batch for _ in range(args.generations)],
            )
            for index, (prompt_id, _, _) in enumerate(batch):
                lo = index * args.generations
                hi = lo + args.generations
                values = rewards[lo:hi]
                observed = torch.as_tensor([value for value in values if value is not None])
                mixed = observed.numel() > 1 and bool(observed.max() > observed.min())
                center = observed.mean().item() if mixed else 0
                std = observed.std(correction=1).item() if mixed else 0
                rows = []
                for j in range(lo, hi):
                    prompt_ids = inputs.input_ids[j, inputs.attention_mask[j].bool()].tolist()
                    reward = rewards[j]
                    advantage = (reward - center) / (std + 1e-4) if mixed and reward is not None else 0
                    row = dict(prompt_id=prompt_id, generation=j - lo, reward=reward, advantage=advantage,
                               prompt_length=len(prompt_ids), tokens=prompt_ids + answers[j])
                    rows.append(row)
                    trace.write(json.dumps(row) + "\n")
                groups.append((mixed, rows))
            trace.flush()
            print(f"calibration rollouts {len(groups)}/{len(questions)}, {sum(m for m, _ in groups)} mixed",
                  flush=True)
    return groups


def replay_batch(rows, pad_id):
    width = max(len(row["tokens"]) for row in rows)
    ids, valid, answers = [], [], []
    for row in rows:
        length = len(row["tokens"])
        padding = width - length
        ids.append([pad_id] * padding + row["tokens"])
        valid.append([0] * padding + [1] * length)
        prefix = padding + row["prompt_length"]
        answers.append([False] * prefix + [True] * (width - prefix))
    ids = torch.tensor(ids, device="cuda")
    mask = torch.tensor(valid, device="cuda")
    positions = mask.cumsum(-1).sub_(1).masked_fill_(mask.eq(0), 1)
    inputs = dict(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False)
    return inputs, torch.tensor(answers, device="cuda")


def calibrate(model, projections, batches, shortlist, budget):
    states, current = {}, {}

    def statistics(name):
        def hook(module, args):
            raw = args[0].flatten(0, 1)
            value = raw[current["mask"].flatten().bool()].float()
            summed = value.sum(0)
            squared = value.square().sum(0)
            peak = value.abs().amax(0)
            amax = raw.abs().amax().clamp_min(torch.finfo(raw.dtype).tiny)
            count = value.shape[0]
            if name in states:
                old_sum, old_sq, old_peak, old_amax, old_count = states[name]
                summed, squared, count = summed + old_sum, squared + old_sq, count + old_count
                peak, amax = torch.maximum(peak, old_peak), torch.maximum(amax, old_amax)
            states[name] = summed, squared, peak, amax, count
        return hook

    hooks = [layer.register_forward_pre_hook(statistics(name)) for name, layer in projections.items()]
    with torch.no_grad():
        for inputs, _, _ in batches:
            current["mask"] = inputs["attention_mask"]
            model(**inputs, logits_to_keep=1)
    for hook in hooks:
        hook.remove()
    profiles, scores, activations = {}, {}, {}
    for name, (summed, squared, peak, amax, count) in states.items():
        variance = ((squared / count) - (summed / count).square()).clamp_min_(0)
        peak_rank = peak.argsort(descending=True, stable=True)
        variance_rank = variance.argsort(descending=True, stable=True)
        candidates = torch.cat((peak_rank[:shortlist], variance_rank[:shortlist])).unique()
        profiles[name] = {"peak_channels": peak_rank[:budget].sort().values,
                          "bounds": {None: amax, "bypass16": amax},
                          "channel_sets": {"variance": variance_rank[:budget].sort().values}}
        scores[name] = (candidates, torch.zeros_like(candidates, dtype=torch.float32),
                        torch.zeros_like(candidates, dtype=torch.float32))

    def capture(name):
        def hook(module, args):
            activations[name] = args[0].detach()
        return hook

    def accumulate(name):
        def hook(module, grad_input, grad_output):
            x = activations.pop(name)
            channels, uniform, weighted = scores[name]
            raw = x.flatten(0, 1)
            conditioned = native_fp4.condition_fp4_input(raw, profiles[name]["bounds"][None])
            packed = native_fp4.pack_fp4_operand(conditioned)
            quantized = native_fp4.decode_fp4_columns(packed, channels, raw.shape[0]).reshape(*x.shape[:2], -1)
            error = x.index_select(-1, channels).float() - quantized
            # One gradient of each response's mean log-prob is propagated
            # through its own prompt and completion positions.
            sensitivity = grad_input[0].index_select(-1, channels).float()
            influence = (error * sensitivity * current["mask"].unsqueeze(-1)).abs().sum(1)
            uniform.add_(influence.sum(0))
            weighted.add_((influence * current["advantage"][:, None]).sum(0))
        return hook

    model.requires_grad_(False)
    hooks = [layer.register_forward_pre_hook(capture(name)) for name, layer in projections.items()]
    hooks += [layer.register_full_backward_hook(accumulate(name)) for name, layer in projections.items()]
    for index, (inputs, answers, advantages) in enumerate(batches):
        current.update(mask=inputs["attention_mask"], advantage=advantages)
        model_inputs = dict(inputs)
        input_ids = model_inputs.pop("input_ids")
        embedding = model.get_input_embeddings()(input_ids).detach().requires_grad_()
        logits = model(inputs_embeds=embedding, **model_inputs).logits
        row, position = answers[:, 1:].nonzero(as_tuple=True)
        selected = logits[row, position].float()
        labels = input_ids[row, position + 1]
        losses = F.cross_entropy(selected, labels, reduction="none")
        (losses / answers.sum(dim=1).clamp_min(1)[row]).sum().backward()
        print(f"calibration sensitivity {index + 1}/{len(batches)}", flush=True)
    for hook in hooks:
        hook.remove()
    mixed = any(bool(advantages.count_nonzero()) for _, _, advantages in batches)
    diagnostics = {}
    for name, (channels, uniform, weighted) in scores.items():
        profile = profiles[name]
        for key, score in (("error", uniform), ("advantage", weighted if mixed else uniform)):
            order = score.argsort(descending=True, stable=True)
            profile["channel_sets"][key] = channels[order[:budget]].sort().values
        diagnostics[name] = {"channels": channels.cpu(), "uniform": uniform.cpu(), "weighted": weighted.cpu()}
    return profiles, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--batch", type=int, default=4, help="Problems per BF16 rollout batch.")
    parser.add_argument("--score-groups", type=int, default=8)
    parser.add_argument("--score-batch", type=int, default=2, help="Responses per sensitivity replay batch.")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args()
    if min(args.count, args.batch, args.score_groups, args.score_batch, args.max_new_tokens) < 1 or args.generations < 2:
        parser.error("Set positive batch sizes, counts and token limits, with at least two generations")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left", local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                local_files_only=True).cuda().eval()
    questions = calibration_questions(args.shard, args.metadata, args.count)
    groups = sample_groups(model, tokenizer, questions, args)
    mixed_groups = [group for mixed, group in groups if mixed]
    selected = mixed_groups[:max(1, args.score_groups * 3 // 4)]
    selected_ids = {group[0]["prompt_id"] for group in selected}
    selected_ids.update([group[0]["prompt_id"] for _, group in groups
                         if group[0]["prompt_id"] not in selected_ids][:args.score_groups - len(selected)])
    sequences = [row for _, group in groups if group[0]["prompt_id"] in selected_ids
                 for row in group if row["reward"] is not None]
    if not sequences:
        raise RuntimeError("The reward scorer did not return any calibration rewards.")
    batches = []
    for start in range(0, len(sequences), args.score_batch):
        batch = sequences[start:start + args.score_batch]
        inputs, answers = replay_batch(batch, tokenizer.pad_token_id)
        weights = torch.tensor([abs(row["advantage"]) for row in batch], device="cuda")
        batches.append((inputs, answers, weights))
    profiles, diagnostics = calibrate(model, layers(model), batches, shortlist=32, budget=16)
    metadata = dict(model=str(args.model), questions=len(groups), scored_groups=len(selected_ids),
                    sampled_mixed_groups=len(mixed_groups), scored_mixed_groups=sum(
                        group[0]["prompt_id"] in selected_ids for group in mixed_groups),
                    scored_responses=len(sequences), max_new_tokens=args.max_new_tokens,
                    calibration_prompt_ids=[i for i, _, _ in questions], scored_prompt_ids=sorted(selected_ids),
                    generations=args.generations, budget=16, shortlist_per_statistic=32)
    metadata["advantage_fallback"] = metadata["scored_mixed_groups"] == 0
    torch.save({"profiles": profiles, "scores": diagnostics, "metadata": metadata}, args.output / "profiles.pt")
    (args.output / "calibration.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print({k: v for k, v in metadata.items() if not k.endswith("_ids")}, flush=True)


if __name__ == "__main__":
    main()
