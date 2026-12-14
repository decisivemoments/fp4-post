"""Cross-check sampled sequences and measure the local effect of substituting the behavior ratio."""
import json
from pathlib import Path
import sys

import numpy as np

from summarize_native_grpo_ratio import write


def check(root, heldout, step):
    ref = Path((heldout / f'step-{step}' / 'complete').read_text().strip())
    previous = [json.loads(line) for line in (ref / 'records.jsonl').read_text().splitlines()]
    matched = reward_matches = total = 0
    values, sequences = [], []
    paths = sorted(root.glob(f'checkpoint-{step}-???.npz'))
    for path in paths:
        with np.load(path) as data:
            valid = data['valid']
            ids = data['tokens']
            for question, tokens, mask, reward in zip(data['questions'], ids, valid, data['rewards'], strict=True):
                row = previous[total]
                assert row['prompt_id'] == question and row['generation'] == total % 8
                matched += int(tokens[mask].tolist() == row['token_ids'])
                reward_matches += int(row['reward'] == reward)
                total += 1
            delta = np.abs(data['train'] - data['rollout'])
            for i, seq in enumerate(ids):
                tail = seq[valid[i]][-256:].tolist()
                grams = list(zip(tail, tail[1:], tail[2:], tail[3:]))
                distinct = len(set(grams))/max(1, len(grams))
                sequences.append(dict(step=step, prompt_id=data['questions'][i], generation=i%8,
                                      terminated=int(data['terminated'][i]), reward=data['rewards'][i],
                                      tokens=valid[i].sum(), tail_distinct4=distinct,
                                      mae=delta[i, valid[i]].mean(), first128=delta[i, :128][valid[i, :128]].mean(),
                                      tail256=delta[i, valid[i]][-256:].mean(),
                                      large=(delta[i, valid[i]] > 10).sum()))
            r = data['rewards'].astype(float).reshape(-1, 8)
            adv = ((r-r.mean(1, keepdims=True))/(r.std(1, ddof=1, keepdims=True)+1e-4)).reshape(-1, 1)
            values.append(np.stack([data['rollout'][valid], data['train'][valid],
                                    np.broadcast_to(adv, valid.shape)[valid]], axis=1))
    roll, train, a = np.concatenate(values).T
    ratio = np.exp(train-roll)
    clipped = ((a > 0) & (ratio > 1.2)) | ((a < 0) & (ratio < .8))
    # Derivative with respect to selected-token log probability, ignoring the common denominator.
    rows = []
    for mode, factor in [('original', np.ones_like(a)), ('ppo', ratio * ~clipped),
                         ('capped_is_2', np.minimum(2, ratio))]:
        grad = np.abs(a * factor)
        rows.append(dict(step=step, answers=total, matching_tokens_sequences=matched, matching_rewards=reward_matches,
                         mode=mode, l2_vs_original=np.linalg.norm(grad)/np.linalg.norm(a),
                         max_abs=grad.max(), top10_squared_share=np.sort(grad**2)[-10:].sum()/np.dot(grad, grad),
                         positive_mass_vs_original=grad[a > 0].sum()/a[a > 0].sum(),
                         negative_mass_vs_original=grad[a < 0].sum()/(-a[a < 0].sum())))
    strata = []
    for name, mask in [('roll_p_ge_99', roll >= np.log(.99)), ('roll_p_lt_99', roll < np.log(.99)),
                       ('roll_p_lt_50', roll < np.log(.5)), ('positive', a > 0), ('negative', a < 0)]:
        delta = (train-roll)[mask]
        strata.append(dict(step=step, bucket=name, tokens=mask.sum(), mae=np.abs(delta).mean(),
                           outside=((ratio[mask] < .8) | (ratio[mask] > 1.2)).mean(),
                           clip=clipped[mask].mean()))
    return rows, strata, sequences


if __name__ == '__main__':
    root, heldout = map(Path, sys.argv[1:])
    rows, strata, sequences = [], [], []
    for step in (200, 300, 400):
        weights, buckets, responses = check(root, heldout, step)
        rows.extend(weights)
        strata.extend(buckets)
        sequences.extend(responses)
    write(root, 'sequences.csv', sequences)
    write(root, 'weights.csv', rows)
    write(root, 'strata.csv', strata)
