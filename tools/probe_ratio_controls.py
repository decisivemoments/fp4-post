"""Replay identical prefixes while independently fixing activation mean and global amax."""
import sys
import time
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from transformers import GenerationConfig

from probe_native_grpo_ratio import (BitLinear, _TokenLogprobs, generate_with_cuda_graph,
                                     load_eval_model, phase, score)


def read_batch(path):
    with np.load(path) as data:
        return {k: torch.tensor(v, device='cuda') for k, v in data.items()}


@torch.no_grad()
def calibrate(model, data):
    # Use a separate 32-row training-style microbatch from the preceding rollout.
    # Capture each unique input's statistics before the shared activation cache.
    profile = {}
    original = BitLinear._native_sparse_mean

    def collect(layer, flat, width):
        mean = original(layer, flat, width)
        profile[layer] = (mean, (flat - mean).abs().amax())
        return mean

    BitLinear._native_sparse_mean = collect
    try:
        r = data['order'][:32]
        ids = torch.cat((data['prompt'], data['tokens']), 1)[r]
        mask = torch.cat((data['prompt_mask'], data['valid']), 1)[r]
        model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(1)-1).masked_fill(mask == 0, 1),
              use_cache=False, logits_to_keep=1)
    finally:
        BitLinear._native_sparse_mean = original
    assert len(profile) >= 112
    return profile


def install(model, profile, mode):
    # Preserve the V + residual + U forward. Setting native_fixed_amax on BitLinear itself
    # would take the Direct branch and bypass W-SVD in the archived implementation.
    globals_ = BitLinear._native_sparse_mean.__globals__
    pack = globals_['pack_fp4_operand']
    condition = globals_['condition_fp4_input']
    original = BitLinear._native_sparse_mean
    state = {}

    def choose(layer, flat, width):
        mean, peak = profile[layer]
        if 'amax' in mode:
            state['peak'] = peak
        return mean if 'mean' in mode else original(layer, flat, width)

    def conditioned(value, *args, **kwargs):
        if 'peak' in state:
            value = condition(value, state.pop('peak'))
        return pack(value, *args, **kwargs)

    for layer in model.modules():
        if isinstance(layer, BitLinear):
            layer._native_sparse_mean = MethodType(choose, layer)
    globals_['pack_fp4_operand'] = conditioned


@torch.no_grad()
def replay(model, tokenizer, batch, width):
    model.eval()
    prompt = batch['prompt']
    target = batch['tokens'][:, :width]
    tracker = _TokenLogprobs(len(target))

    def force(ids, scores):
        tracker(ids, scores)
        col = ids.shape[1] - prompt.shape[1]
        return torch.full_like(scores, -torch.inf).scatter_(1, target[:, col:col+1], 0.)

    config = GenerationConfig(pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                              max_new_tokens=batch['tokens'].shape[1], use_cache=True, do_sample=False)

    def stop(ids, scores):
        return ids.shape[1] >= prompt.shape[1] + width

    output = generate_with_cuda_graph(model, model.generate, input_ids=prompt, attention_mask=batch['prompt_mask'],
                                      generation_config=config, use_model_defaults=False,
                                      logits_processor=[force], stopping_criteria=[stop], set_mean_phase=phase)
    tracker.finish(output)
    assert torch.equal(output[:, prompt.shape[1]:], target)
    return torch.stack(tracker.chosen, 1)


@torch.no_grad()
def main():
    root, checkpoint, model_dir = map(Path, sys.argv[1:4])
    mode = sys.argv[4]
    torch.manual_seed(42)
    model, tokenizer = load_eval_model(model_dir, checkpoint, 'moving_mean_64_w_svd', None)
    model.gradient_checkpointing_enable()
    profile = calibrate(model, read_batch(root / f'{checkpoint.name}-000.npz'))
    install(model, profile, mode)
    batch = read_batch(root / f'{checkpoint.name}-016.npz')
    width = 256
    rollout = replay(model, tokenizer, batch, width)
    ids = torch.cat((batch['prompt'], batch['tokens']), 1)
    mask = torch.cat((batch['prompt_mask'], batch['valid']), 1)
    model.train()
    results = dict(rollout=rollout)
    for key in ('train', 'aligned'):
        values = torch.empty_like(rollout)
        for rows in batch['order'].split(32):
            values[rows] = score(model, ids[rows], mask[rows], batch['tokens'].shape[1], key == 'aligned')[:, :width]
        results[key] = values
    if mode == 'baseline':
        for key, value in results.items():
            torch.testing.assert_close(value, batch[key][:, :width], atol=1e-5, rtol=0)
    valid = batch['valid'][:, :width]
    for key in ('train', 'aligned'):
        delta = (results[key] - rollout)[valid]
        assert torch.isfinite(delta).all()
        print(time.strftime('%FT%T'), checkpoint.name, mode, key, len(profile), delta.abs().mean().item(),
              ((delta.exp() < .8) | (delta.exp() > 1.2)).float().mean().item(), flush=True)
    np.savez(root / f'control-{checkpoint.name}-{mode}.npz', valid=valid.cpu().numpy(),
             **{k: v.cpu().numpy() for k, v in results.items()})


if __name__ == '__main__':
    main()
