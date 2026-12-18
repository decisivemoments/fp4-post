"""Validate D450 free rollouts and compare question-level means with Native."""
import csv
import json
from pathlib import Path
import random
from statistics import mean
import sys


def read(root, mode, arm="D", step=450):
    ids = json.loads((root/'manifest.json').read_text())['panel'][:128]
    path = root/'paired'/f'{step}-{arm}-{mode}.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(set(ids)) == 128
    assert [(x['prompt_id'],x['generation']) for x in rows] == [(i,j) for i in ids for j in range(8)]
    for x in rows:
        t = x['token_ids']
        assert len(t)==x['length'] and 0<len(t)<=1024
        assert not set(t[:-1]).intersection((151645,151643))
        stop = t[-1] if t[-1] in (151645,151643) else None
        assert stop == x['stop_id'] and x['terminated'] == (stop is not None)
        assert stop or len(t)==1024
    for i in range(0,len(rows),8):
        group = rows[i:i+8]
        assert all(x['group_hits']==sum(y['reward'] for y in group) for x in group)
    return ids, rows


metrics = dict(reward=lambda x:x['reward'], im_end=lambda x:x['stop_id']==151645,
               endoftext=lambda x:x['stop_id']==151643, truncated=lambda x:not x['terminated'],
               repeated=lambda x:x['loop_start'] is not None,
               clean_hit=lambda x:x['reward'] and x['terminated'] and x['loop_start'] is None,
               mixed=lambda x:0<x['group_hits']<8, length=lambda x:x['length'])


def summarize(pro, ppu):
    ids, native = read(pro,'native')
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['device','mode','metric','native','candidate','candidate_minus_native','lo','hi'])
    for device, root in [('pro',pro),('ppu',ppu)]:
        for mode in ('qdq','rounded'):
            other, rows = read(root,mode)
            assert ids == other
            for key, fn in metrics.items():
                a, b = list(map(fn,native)), list(map(fn,rows))
                diff = [mean(b[i:i+8])-mean(a[i:i+8]) for i in range(0,1024,8)]
                rng = random.Random(42)
                boot = sorted(sum(rng.choices(diff,k=128))/128 for _ in range(10000))
                writer.writerow([device,mode,key,mean(a),mean(b),mean(diff),boot[250],boot[9749]])


if __name__ == '__main__':
    summarize(*map(Path,sys.argv[1:]))
