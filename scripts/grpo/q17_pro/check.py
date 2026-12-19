"""Validate a finished pilot or the first three updates of a live run."""
import hashlib
import json
import re
import sys
from pathlib import Path
from statistics import mean


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check(root, arm, folder, micro):
    batch = root/arm/folder/f'batch-{micro}-rollout-64'
    train = batch/'train'
    log = (batch/'train.log').read_text()
    digest = hashlib.sha256((root/'kall.pt').read_bytes()).hexdigest()
    assert log.count(f'Fixed svd={arm=="D"} recipe=meanall projections=196 groups=112 profile_sha256={digest}') == 4
    args = json.loads((train/'training_arguments.json').read_text())
    assert args['chat_template_kwargs'] == {'enable_thinking': False}
    assert args['max_steps'] == (1000 if folder == 'main' else 3)
    assert args['learning_rate'] == 1e-6 and args['lr_scheduler_type'] == 'constant'
    assert args['gradient_accumulation_steps'] == args['steps_per_generation'] == 64//micro
    assert args['per_device_train_batch_size'] == micro and args['generation_batch_size'] == 256
    assert args['num_generations'] == 8 and args['max_completion_length'] == 1024
    assert 'PASS first 3 updates' in log
    stats = rows(train/'activation_stats/steps.jsonl')[:3]
    assert [s['step'] for s in stats] == [1,2,3]
    count = 0
    for rank in range(4):
        for step in range(1,4):
            assert f'NONTHINKING_OK rank={rank} step={step-1} rows=64' in log
            assert f'POSITION_OK rank={rank} step={step} batches={64//micro}' in log
            assert (train/f'activation_stats/step-{step:03d}-rank{rank}.pt').stat().st_size > 0
        records = rows(train/f'same-weight-logprobs-rank{rank}.jsonl')[:6]
        assert [(r['optimizer_step'], r['row']) for r in records] == [(i,j) for i in range(3) for j in range(2)]
        for r in records:
            assert r['rollout_batch_size'] == 64
            assert r['position_aligned_raw'] == r['rollout_behavior'] and len(r['completion_ids']) == len(r['rollout_behavior']) > 0
            count += len(r['completion_ids'])
    assert log.count('VERSION_BUMP') >= 12
    assert all(r['sequences']==256 and r['questions']==32 for r in stats)
    generation = [float(t) for t in re.findall(r'GENERATION_SECONDS ([0-9.]+)', log)]
    return dict(arm=arm, micro=micro, checked_tokens=count, hashes=[s['prompt_hash'] for s in stats],
                seconds=mean(s['step_seconds'] for s in stats[1:]),
                generation_seconds=mean(generation[4:12]) if len(generation)>=12 else None,
                peak_mib=max(m[1] for s in stats for m in s['memory_mib']),
                min_free_mib=min(m[2] for s in stats for m in s['memory_mib']))


if __name__ == '__main__':
    root, arm, folder, m = sys.argv[1:]
    print(json.dumps(check(Path(root), arm, folder, int(m))))
