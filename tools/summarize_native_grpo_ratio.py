"""Aggregate selected-token ratios with TRL microbatch and pooled denominators."""
import csv
import json
import sys
from pathlib import Path

import numpy as np


def write(root, name, rows):
    with (root / name).open('w') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def metrics(d):
    ratio = np.exp(d)
    q = np.quantile(ratio, [.01, .05, .5, .95, .99, .999])
    return dict(tokens=len(d), mean_ratio=ratio.mean(), p01=q[0], p05=q[1], p50=q[2], p95=q[3], p99=q[4],
                p999=q[5], maximum=ratio.max(), mean_log_ratio=d.mean(), mae=np.abs(d).mean(),
                below=(ratio < .8).mean(), above=(ratio > 1.2).mean(),
                outside=((ratio < .8) | (ratio > 1.2)).mean())


def analyze(root, step, paths, mode, by_group):
    pooled, micro, active_values, eos_values, negative, mixed = [], [], [], [], [], 0
    total_clip = total_rewards = total_eos = total_active = active_clip = 0
    prompts = []
    for path in paths:
        with np.load(path) as data:
            valid, order, rewards = data['valid'], data['order'], data['rewards'].reshape(-1, 8)
            prompt = data['questions'].reshape(-1, 8)
            assert (prompt == prompt[:, :1]).all() and len(rewards) == 16
            prompts.extend(prompt[:, 0].tolist())
            assert sorted(order.tolist()) == list(range(128))
            adv = (rewards - rewards.mean(1, keepdims=True)).reshape(-1, 1)
            mixed += (adv[::8] != 0).sum()
            total_rewards += rewards.sum()
            total_eos += data['terminated'].sum()
            d = data[mode].astype(float) - data['rollout']
            ratio = np.exp(d)
            low = (ratio < .8) & (adv < 0) & valid
            high = (ratio > 1.2) & (adv > 0) & valid
            clipped = low | high
            active = valid & (adv != 0)
            assert not (clipped & ~active).any()
            total_active += active.sum()
            total_clip += clipped.sum()
            active_clip += (clipped & active).sum()
            pooled.append(d[valid])
            active_values.append(d[active])
            negative.append(ratio[valid & (adv < 0)])
            eos_values.append(d[np.arange(len(valid)), valid.sum(1)-1][data['terminated']])
            for rows in order.reshape(-1, 32):
                micro.append([x[rows].sum() / valid[rows].sum() for x in (low, high, clipped)])
            for i, q in enumerate(prompt[:, 0]):
                rows = slice(8*i, 8*i+8)
                by_group.append(dict(step=step, mode=mode, prompt_id=q, reward_sum=rewards[i].sum(),
                                     active=active[rows].sum(), clipped=clipped[rows].sum(),
                                     **metrics(d[rows][valid[rows]])))
    assert prompts == json.loads((root / 'prompt-manifest.json').read_text())[:len(prompts)]
    low_mean, high_mean, region = np.mean(micro, axis=0)
    d = np.concatenate(pooled)
    neg = np.concatenate(negative)
    active_d = np.concatenate(active_values)
    active_out = metrics(active_d)['outside'] if total_active else np.nan
    n = len(prompts)*8
    return dict(step=step, mode=mode, answers=n, correct=total_rewards, capped=n-total_eos,
                mixed=mixed, **metrics(d), low_mean=low_mean, high_mean=high_mean, region_mean=region,
                clipped=total_clip, pooled_clip=total_clip/len(d), active=total_active,
                active_clip=active_clip/total_active if total_active else np.nan, active_outside=active_out,
                negative_max=neg.max() if len(neg) else np.nan, negative_over_10=(neg > 10).sum(),
                eos_mae=np.abs(np.concatenate(eos_values)).mean())


def main(root):
    summary, groups, controls = [], [], []
    for step in (200, 300, 400):
        paths = sorted(root.glob(f'checkpoint-{step}-???.npz'))
        if not paths:
            continue
        for mode in ('train', 'aligned'):
            row = analyze(root, step, paths, mode, groups)
            summary.append(row)
            print(step, mode, row['answers'], *(f'{k}={row[k]:.5g}' for k in
                  ('mae','p05','p50','p95','outside','region_mean','active_clip','negative_max')))
        for path in sorted(root.glob(f'control-checkpoint-{step}-*.npz')):
            with np.load(path) as data:
                for mode in ('train', 'aligned'):
                    d = (data[mode].astype(float) - data['rollout'])[data['valid']]
                    controls.append(dict(step=step, profile=path.stem.split('-')[-1], mode=mode, **metrics(d)))
    if summary:
        write(root, 'summary.csv', summary)
        write(root, 'groups.csv', groups)
    if controls:
        write(root, 'controls.csv', controls)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
