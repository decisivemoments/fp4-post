"""Matched Step 0 quality study on Qwen3-0.6B. Each process owns one recipe."""
import json
import random
import sys
import time
from pathlib import Path
from types import MethodType

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import GenerationConfig

from probe_native_grpo_ratio import (BitLinear, _TokenLogprobs, custom_accuracy_reward, generate_with_cuda_graph,
                                     load_eval_model, phase, score)

ASSETS = Path('outputs/assets/deepmath-grpo')
MODEL = Path('/cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B')
BATCH = 32


def table(i):
    return pq.read_table(ASSETS / f'train-{i:05d}-of-00010.parquet', columns=['prompt', 'solution'])


def prepare(root):
    def text(p):
        return ' '.join(' '.join(m['content'] for m in p if m['role'] == 'user').split())

    seen = {text(p) for i in (1, 2, 5, 6, 7, 8, 9) for p in table(i)['prompt'].to_pylist()}
    eligible = []
    for i, p in enumerate(table(3)['prompt'].to_pylist()):
        key = text(p)
        if key and key not in seen:
            eligible.append(i)
            seen.add(key)
    first = json.loads((root / 'previous.json').read_text())
    assert len(first) == 128 and set(first) <= set(eligible)
    panel = first + random.Random(124).sample([i for i in eligible if i not in first], 128)
    cal = random.Random(42).sample(range(len(table(1))), 256)
    manifest = dict(panel=panel, calibration=cal)
    path = root / 'manifest.json'
    if path.exists():
        assert json.loads(path.read_text()) == manifest
    path.write_text(json.dumps(manifest, indent=2))


def generate(model, tokenizer, inputs, count, seed, tap=None):
    cfg = GenerationConfig(pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                           max_new_tokens=count, do_sample=True, temperature=1., top_p=1., top_k=0, use_cache=True)
    torch.manual_seed(seed)
    out = generate_with_cuda_graph(model.eval(), model.generate, set_mean_phase=phase, **inputs,
                                   generation_config=cfg, use_model_defaults=False,
                                   logits_processor=[tap] if tap else [])
    tokens = out[:, inputs.input_ids.shape[1]:]
    eos = tokens.eq(cfg.eos_token_id)
    valid = eos.cumsum(1).eq(eos.long())
    return out, tokens, valid, eos.any(1)


def tokenize(tokenizer, data, ids):
    return tokenizer.apply_chat_template([data['prompt'][i].as_py() for i in ids], tokenize=True,
                                         return_dict=True, return_tensors='pt', padding=True,
                                         add_generation_prompt=True).to('cuda')


def positions(mask):
    return (mask.cumsum(1) - 1).masked_fill(mask == 0, 1)


@torch.no_grad()
def calibrate(root, ids):
    teacher, tok = load_eval_model(MODEL, None, 'bf16', None)
    inputs = tokenize(tok, table(1), ids)
    out, tokens, valid, _ = generate(teacher, tok, inputs, 1024, 142)
    mask = torch.cat((inputs.attention_mask, valid), 1)
    torch.save((out.cpu(), mask.cpu()), root / 'calibration.pt')
    stats = {}

    def collect(layer, args):
        x = args[0][live]
        key = layer.key
        total = x.sum(dim=0, dtype=torch.float32)
        lo, hi = x.aminmax(dim=0)
        if key in stats:
            last, low, high = stats[key]
            total += last
            lo, hi = torch.minimum(low, lo), torch.maximum(high, hi)
        stats[key] = total, lo, hi

    for name, layer in teacher.named_modules():
        if name.endswith(('.q_proj', '.o_proj', '.gate_proj', '.down_proj')):
            layer.key = name
            layer.register_forward_pre_hook(collect)
    for i in range(0, len(ids), 16):
        m = mask[i:i+16]
        live = m.bool()
        teacher(input_ids=out[i:i+16], attention_mask=m, position_ids=positions(m), use_cache=False, logits_to_keep=1)
    assert len(stats) == 112
    profile = {}
    for name, (total, lo, hi) in stats.items():
        mean = (total / mask.sum()).bfloat16()
        idx = mean.abs().topk(64).indices
        mu = torch.zeros_like(mean).scatter_(0, idx, mean[idx])
        raw = torch.maximum(hi.abs(), lo.abs()).max()
        centered = torch.maximum((hi-mu).abs(), (lo-mu).abs()).max()
        profile[name] = (mu.cpu(), raw.cpu(), centered.cpu())
    torch.save(profile, root / 'profile.tmp')
    (root / 'profile.tmp').replace(root / 'profile.pt')


def configure(model, mode, root):
    svd = [m for m in model.modules() if isinstance(m, BitLinear) and m.is_svd_quant]
    assert len(svd) == (196 if mode in 'CDEFG' else 0)
    counts = torch.zeros(2, dtype=torch.float64, device='cuda')
    if mode == 'C':
        for layer in svd:
            layer.native_moving_mean_width = 0
    if mode not in 'EFG':
        return counts
    profile = torch.load(root / 'profile.pt', map_location='cuda', weights_only=True)
    env = BitLinear._native_sparse_mean.__globals__
    pack, condition = env['pack_fp4_operand'], env['condition_fp4_input']
    state = {}

    def choose(layer, flat, width):
        if mode in 'FG':
            state['peak'] = layer.peak
        return layer.mu

    def conditioned(value, *args, **kwargs):
        if 'peak' in state:
            peak = state.pop('peak')
            if BitLinear.rollout_mean_phase in ('prefill', 'decode'):
                counts[0].add_((value.abs() > peak).sum(dtype=torch.int32))
                counts[1].add_(value.numel())
            value = condition(value, peak)
        return pack(value, *args, **kwargs)

    # Keep the W-SVD forward intact. G uses a zero correction and the raw amax.
    for layer in svd:
        name = layer.layer_name.replace('.k_proj', '.q_proj').replace('.v_proj', '.q_proj')
        mu, raw, centered = profile[name.replace('.up_proj', '.gate_proj')]
        layer.mu = torch.zeros_like(mu) if mode == 'G' else mu
        layer.peak = raw if mode == 'G' else centered
        layer._native_sparse_mean = MethodType(choose, layer)
    env['pack_fp4_operand'] = conditioned
    return counts


class Tap(_TokenLogprobs):
    def __init__(self, n):
        super().__init__(n)
        self.snapshots = []

    def __call__(self, input_ids, scores):
        if (len(self.chosen) + int(self.previous is not None)) % 64 == 0:
            self.snapshots.append(scores.detach().clone())
        return super().__call__(input_ids, scores)


@torch.no_grad()
def teacher_kl(teacher, ids, mask, valid, tap):
    steps = torch.arange(0, valid.shape[1], 64, device='cuda')
    assert len(steps) == len(tap.snapshots)
    result = []
    for i in range(0, len(ids), 16):
        m = mask[i:i+16]
        indices = steps + ids.shape[1] - valid.shape[1] - 1
        ref = teacher(input_ids=ids[i:i+16], attention_mask=m, position_ids=positions(m), use_cache=False,
                      logits_to_keep=indices).logits.float().log_softmax(-1)
        hyp = torch.stack([v[i:i+16] for v in tap.snapshots], 1).float().log_softmax(-1)
        result.append((ref.exp() * (ref - hyp)).sum(-1))
    return torch.cat(result)


@torch.no_grad()
def run(root, mode, panel, start, end):
    torch.manual_seed(42)
    recipe = {'A': 'bf16', 'B': 'direct'}.get(mode, 'moving_mean_64_w_svd')
    model, tok = load_eval_model(MODEL, None, recipe, None)
    model.gradient_checkpointing_enable()
    teacher, _ = load_eval_model(MODEL, None, 'bf16', None)
    counts = configure(model, mode, root)
    data = table(3)
    begin = time.monotonic()
    for offset in range(start, end, BATCH):
        path = root / f'{mode}-{offset:03}.npz'
        if path.exists():
            continue
        questions = np.repeat(panel[offset:offset+BATCH], 8).tolist()
        inputs = tokenize(tok, data, questions)
        tap = Tap(len(questions))
        counts.zero_()
        out, tokens, valid, terminated = generate(model, tok, inputs, 1024, 42 + offset, tap)
        tap.finish(out)
        rollout = torch.stack(tap.chosen, 1)
        assert rollout.shape == tokens.shape and BitLinear.rollout_mean_phase is None
        mask = torch.cat((inputs.attention_mask, valid), 1)
        kl = teacher_kl(teacher, out, mask, valid, tap)
        del tap
        texts = tok.batch_decode([t[m].tolist() for t, m in zip(tokens, valid)], skip_special_tokens=True)
        rewards = custom_accuracy_reward([[{'role':'assistant', 'content':s}] for s in texts],
                                         [data['solution'][q].as_py() for q in questions])
        assert set(rewards) <= {0, 1}
        order = torch.randperm(len(tokens), generator=torch.Generator().manual_seed(42+offset)).cuda()
        results = dict(rollout=rollout, tokens=tokens, valid=valid, terminated=terminated, kl=kl,
                       counts=counts, prompt=inputs.input_ids, prompt_mask=inputs.attention_mask, order=order)
        model.train()
        for key in ('train', 'aligned'):
            x = torch.empty_like(rollout)
            for rows in order.split(32):
                x[rows] = score(model, out[rows], mask[rows], tokens.shape[1], key == 'aligned')
            results[key] = x
        assert all(torch.isfinite(v).all() for v in results.values())
        assert (counts[1] > 0).item() == (mode in 'FG')
        tmp = path.with_suffix('.tmp.npz')
        np.savez(tmp, questions=questions, rewards=rewards, **{k:v.cpu().numpy() for k,v in results.items()})
        tmp.replace(path)
        done = offset + BATCH
        elapsed = time.monotonic() - begin
        print(time.strftime('%FT%T'), mode, f'{done}/{end} correct={sum(rewards)} '
              f'elapsed={elapsed:.1f}s eta={elapsed*(end-done)/(done-start):.1f}s', flush=True)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    task = sys.argv[2]
    if task == 'prepare':
        prepare(root)
    else:
        manifest = json.loads((root / 'manifest.json').read_text())
        if task == 'calibrate':
            calibrate(root, manifest['calibration'])
        else:
            run(root, task, manifest['panel'], *map(int, sys.argv[3:5]))
