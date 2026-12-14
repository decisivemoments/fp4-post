"""Validate matched prompt groups and estimate uncertainty by resampling prompts and whole rollout batches."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

MODES = dict(A='BF16', B='Direct', C='SVD', D='SVD_Moving64', E='SVD_Fixed64',
             F='SVD_Fixed64_fixed_amax', G='SVD_fixed_amax')
METRICS = ('accuracy', 'pass8', 'effective', 'capped', 'length')


def write(path, rows):
    with path.open('w') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def load(root, label, panel, size):
    groups, diffs, aligned, kls = [], [], [], []
    counts = np.zeros(2)
    for offset in range(0, size, 32):
        with np.load(root / f'{label}-{offset:03}.npz') as z:
            assert np.array_equal(z['questions'], np.repeat(panel[offset:offset+32], 8))
            rewards = z['rewards'].reshape(32, 8)
            valid = z['valid']
            assert valid.shape == (256, 1024) and np.isin(rewards, [0, 1]).all()
            assert (valid[:, 1:] <= valid[:, :-1]).all()
            assert not ((~z['terminated']) & (valid.sum(1) != 1024)).any()
            lengths = valid.sum(1).reshape(32, 8)
            hits = rewards.sum(1)
            cap_mask = (~z['terminated']).reshape(32, 8)
            caps = cap_mask.sum(1)
            correct_and_ended = (rewards * ~cap_mask).sum(1)
            correct_and_capped = (rewards * cap_mask).sum(1)
            diffs.append((z['train']-z['rollout'])[valid].astype(float))
            aligned.append((z['aligned']-z['rollout'])[valid].astype(float))
            kls.append(z['kl'][valid[:, ::64]].astype(float))
            counts += z['counts']
            for i in range(32):
                groups.append(dict(label=label, prompt=panel[offset+i], batch=offset//32, accuracy=hits[i]/8,
                                   pass8=int(hits[i]>0), effective=int(0<hits[i]<8), capped=caps[i]/8,
                                   correct_ended=int(correct_and_ended[i]), correct_capped=int(correct_and_capped[i]),
                                   length=lengths[i].mean()))
    d, a, k = map(np.concatenate, (diffs, aligned, kls))
    assert min(k) > -1e-4 and all(np.isfinite(x).all() for x in (d,a,k))
    out = dict(label=label, mode=MODES[label], questions=size, completions=size*8,
               **{key:np.mean([r[key] for r in groups]) for key in METRICS},
               correct_ended=sum(r['correct_ended'] for r in groups),
               correct_capped=sum(r['correct_capped'] for r in groups),
               tokens=len(d), kl_positions=len(k), teacher_kl=k.mean(),
               default_mae=np.abs(d).mean(), aligned_mae=np.abs(a).mean(),
               aligned_outside=((a<np.log(.8)) | (a>np.log(1.2))).mean(),
               clipped_elements=int(counts[0]), observed_elements=int(counts[1]),
               saturate=counts[0]/counts[1] if counts[1] else '')
    return out, groups


def compare(groups):
    pairs = ['FB','FD','FC','FE','FG','EB','EC','ED','CB','DC','GC','DB','FA']
    rng = np.random.default_rng(42)
    n = len(groups['A'])
    draw = rng.integers(n, size=(10000, n), dtype=np.int32)
    blocks = rng.integers(n//32, size=(10000, n//32))
    for u, v in pairs:
        for m in METRICS:
            delta = np.array([a[m]-b[m] for a,b in zip(groups[u], groups[v], strict=True)])
            lo, hi = np.quantile(delta[draw].mean(1), [.025, .975])
            blo, bhi = np.quantile(delta.reshape(-1,32).mean(1)[blocks].mean(1), [.025,.975])
            yield dict(pair=f'{u}-{v}', metric=m, delta=delta.mean(), low=lo, high=hi,
                       batch_low=blo, batch_high=bhi, more=(delta>0).sum(), less=(delta<0).sum(),
                       ties=(delta==0).sum())


def main(root, size):
    panel = json.loads((root/'manifest.json').read_text())['panel']
    assert len(set(panel)) == len(panel) == 256
    groups = {}
    summary = []
    for label in MODES:
        row, groups[label] = load(root, label, panel, size)
        summary.append(row)
        print(label, *(f'{key}={row[key]:.5g}' for key in (*METRICS,'teacher_kl','aligned_mae','aligned_outside')))
    if size == 256:
        write(root/'summary.csv', summary)
        write(root/'prompts.csv', sum(groups.values(), []))
        write(root/'paired.csv', list(compare(groups)))


def secondary(root):
    panel = json.loads((root/'manifest.json').read_text())['panel']
    data, summary, pairs = {}, [], []
    for label in MODES:
        with np.load(root / f'extra-{label}.npz') as z:
            assert np.array_equal(z['questions'], panel)
            data[label] = {key:z[key].astype(float) for key in ('rewards','capped','kl_sum','kl_count','lengths')}
            assert np.array_equal(data[label]['kl_count'], data['A']['kl_count'])
            summary.append(dict(label=label, mode=MODES[label], correct=int(z['rewards'].sum()),
                                accuracy=z['rewards'].mean(), capped=z['capped'].mean(),
                                length=z['lengths'].mean(), common_positions=z['kl_count'].sum(),
                                common_kl=z['kl_sum'].sum()/z['kl_count'].sum()))
    draw = np.random.default_rng(42).integers(256, size=(10000,256))
    for u, v in ('FB','FD','FC','FE','FG','EB','EC','ED','CB','DC','GC','DB','FA'):
        for key in ('rewards','capped','kl_sum'):
            d = data[u][key]-data[v][key]
            denominator = data[u]['kl_count'] if key == 'kl_sum' else np.ones_like(d)
            lo, hi = np.quantile(d[draw].sum(1)/denominator[draw].sum(1), [.025,.975])
            pairs.append(dict(pair=f'{u}-{v}', metric=key if key != 'kl_sum' else 'common_kl',
                              delta=d.sum()/denominator.sum(), low=lo, high=hi))
    write(root/'secondary.csv', summary)
    write(root/'secondary_paired.csv', pairs)


if __name__ == '__main__':
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv)>2 else 256)
    if all((Path(sys.argv[1]) / f'extra-{label}.npz').exists() for label in MODES):
        secondary(Path(sys.argv[1]))
