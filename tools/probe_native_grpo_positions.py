"""Replay an online completion with identical or shifted rotary positions."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LogitsProcessorList

from grpo import MetisArgs, replace_model_with_metis, set_native_fixed_profile
from rollout_cuda_graph import generate_with_cuda_graph
from same_weight_logprobs import _TokenLogprobs


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--padding", type=int, default=97)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                local_files_only=True).cuda().eval()
    model = replace_model_with_metis(model, MetisArgs(native_fp4=True, enable_forward_svd=False,
                                                     enable_activation_svd=False, enable_backward_svd=False)).eval()
    calibration = torch.load(args.calibration, map_location="cpu", weights_only=True)
    set_native_fixed_profile(model, calibration["profiles"], "fixed_mean_bias16")
    row = json.loads(args.trace.read_text().splitlines()[0])
    target = torch.tensor([row["completion_ids"][:args.tokens]], device="cuda")
    prompt = torch.tensor([[pad_id] * args.padding + row["prompt_ids"]], device="cuda")
    prompt_mask = torch.ones_like(prompt)
    prompt_mask[:, :args.padding] = 0
    sequence = torch.cat((prompt, target), dim=1)
    mask = torch.cat((prompt_mask, torch.ones_like(target)), dim=1)
    positions = mask.cumsum(-1).sub(1).masked_fill(mask.eq(0), 1)

    def full(position_ids):
        output = model(input_ids=sequence, attention_mask=mask, use_cache=False,
                       logits_to_keep=target.shape[1] + 1, position_ids=position_ids).logits
        return output[:, :-1].float().log_softmax(-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)

    def generation(graph):
        tracker = _TokenLogprobs(1)

        def process(ids, scores):
            tracker(ids, scores)
            forced = target[:, ids.shape[1] - prompt.shape[1]:ids.shape[1] - prompt.shape[1] + 1]
            return torch.full_like(scores, -torch.inf).scatter(1, forced, 0.0)

        params = dict(input_ids=prompt, attention_mask=prompt_mask,
                      generation_config=GenerationConfig(pad_token_id=pad_id, do_sample=False,
                                                         max_new_tokens=target.shape[1], use_cache=True),
                      logits_processor=LogitsProcessorList([process]))
        output = (generate_with_cuda_graph(model, model.generate, **params) if graph else model.generate(**params))
        tracker.finish(output)
        torch.testing.assert_close(output, sequence, rtol=0, atol=0)
        return torch.stack(tracker.chosen, dim=1)

    reference = full(positions)
    default = full(None)
    dynamic = generation(False)
    static = generation(True)
    online_rollout = torch.tensor([row["rollout_raw"][:args.tokens]], device="cuda")
    online_full = torch.tensor([row["train_raw"][:args.tokens]], device="cuda")
    for label, a, b in (
        ("full_explicit_vs_default", reference, default),
        ("full_explicit_vs_dynamic_decode", reference, dynamic),
        ("full_explicit_vs_graph_decode", reference, static),
        ("dynamic_vs_graph_decode", dynamic, static),
        ("online_rollout_vs_graph_decode", online_rollout, static),
        ("online_train_vs_full_explicit", online_full, reference),
    ):
        delta = (a - b).abs().flatten()
        print(json.dumps(dict(comparison=label, tokens=delta.numel(), exact=int(delta.eq(0).sum()),
                              p95=delta.quantile(.95).item(), max=delta.max().item())), flush=True)


if __name__ == "__main__":
    main()
