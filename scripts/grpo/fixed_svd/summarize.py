"""Compare matched online windows, diagnostic token traces, and the 128-question panel."""
import csv
import json
from pathlib import Path
import sys

import numpy as np


def write(root, name, rows):
    if rows:
        with (root/name).open('w') as f:
            w = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


def metrics(arm, p):
    state = json.loads((p/'trainer_state.json').read_text())
    history = {r['step']:r for r in state['log_history'] if 'reward' in r}
    for lo,hi in [(201,220),(221,250),(251,280),(281,300),(301,320),(321,340),(341,360),
                  (361,380),(381,400),(401,420),(421,450),(301,400),(401,450)]:
        if hi > state['global_step']:
            continue
        values = [history[i] for i in range(lo, hi+1)]
        def column(key):
            return np.array([r[key] for r in values])
        assert np.allclose(column('learning_rate'),1e-6,rtol=1e-6,atol=0)
        yield dict(arm=arm,first=lo,last=hi,reward=column('reward').mean(),
                   capped=column('completions/clipped_ratio').mean(), length=column('completions/mean_length').mean(),
                   grad_median=np.median(column('grad_norm')), grad_max=column('grad_norm').max(),
                   entropy=column('entropy').mean(), zero_std=column('frac_reward_zero_std').mean(),
                   step_seconds=column('step_time').mean())


def traces(arm, output):
    by_step = {}
    for path in sorted(output.glob('same-weight-logprobs-rank*.jsonl')):
        for row in map(json.loads, path.read_text().splitlines()):
            delta = np.subtract(row['position_aligned_raw'], row['rollout_behavior'])
            by_step.setdefault(row['optimizer_step'], []).append(delta)
    for step, seq in sorted(by_step.items()):
        d = np.concatenate(seq)
        yield dict(arm=arm,step=step,sequences=len(seq),tokens=len(d),mae=np.abs(d).mean(),
                   p99=np.quantile(np.abs(d),.99),outside=((d<np.log(.8))|(d>np.log(1.2))).mean())


def parse_eval(path, panel):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 1024
    assert [(r['prompt_id'],r['generation']) for r in rows] == [(i,k) for i in panel for k in range(8)]
    rewards = np.array([r['reward'] for r in rows]).reshape(128,8)
    return dict(accuracy=rewards.mean(1),pass8=rewards.max(1),effective=rewards.max(1)-rewards.min(1),
                capped=np.array([not r['terminated'] for r in rows]).reshape(128,8).mean(1),
                length=np.array([r['length'] for r in rows]).reshape(128,8).mean(1))


def main(root):
    exp = root.parent/'native-moving-panel-2026-12-12/qwen3-06/moving_mean_64_w_svd'
    old = exp/'heldout-200-300-400-2026-12-14.42XvuW'
    panel = json.loads((old/'prompt-manifest.json').read_text())
    online, trace, results, comparisons = [], [], {}, []
    for arm in ('moving','mean64','amax'):
        base = exp/'resume-200-to-2253-save10' if arm == 'moving' else root/arm
        output = base/'batch-32-rollout-128/train'
        complete = [p for p in output.glob('checkpoint-*') if (p/'trainer_state.json').exists()]
        last = max(complete,key=lambda p:int(p.name.split('-')[-1]))
        online.extend(metrics(arm, last))
        if arm != 'moving':
            trace.extend(traces(arm, output))
        for step in (200,300,400,450):
            if arm == 'moving' and step == 450:
                continue
            path = (Path((old/f'step-{step}/complete').read_text().strip())/'records.jsonl'
                    if arm=='moving' else base/f'heldout-{step}.jsonl')
            if path.exists():
                results[arm,step] = parse_eval(path,panel)
    draw = np.random.default_rng(42).integers(128,size=(10000,128))
    for (arm,step), values in results.items():
        for ref in ((arm,200),(arm,300),('moving',step),('amax',step)):
            if ref not in results or ref == (arm,step) or (arm=='moving' and ref[0]!='moving'):
                continue
            for key,v in values.items():
                diff = v - results[ref][key]
                low,high = np.quantile(diff[draw].mean(1),[.025,.975])
                comparisons.append(dict(arm=arm,step=step,reference=ref[0],ref_step=ref[1],metric=key,
                                        delta=diff.mean(),lo=low,hi=high))
    write(root,'online.csv',online)
    write(root,'traces.csv',trace)
    write(root,'heldout.csv',[dict(arm=a,step=s,**{k:v.mean() for k,v in res.items()})
                              for (a,s),res in results.items()])
    write(root,'paired.csv',comparisons)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
