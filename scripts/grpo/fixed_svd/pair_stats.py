"""Summarize matched G8 free generations with question-level paired bootstrap."""
import csv
import json
import random
import statistics as st
import sys
from pathlib import Path


def metrics(rows):
    return [st.mean(metric(x) for x in rows) for metric in (
        lambda x:x['reward'],lambda x:x['terminated'],lambda x:x['loop_start'] is not None,
        lambda x:x['reward'] and x['terminated'] and x['loop_start'] is None,
        lambda x:x['length'],lambda x:x['reward'] and not x['terminated'],
        lambda x:0<x['group_hits']<8)]


root=Path(sys.argv[1])
manifest=json.loads((root/'manifest.json').read_text())
ids=manifest['panel'][:128]
assert len(set(ids))==128
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['arm','step','metric','native','qdq','native_minus_qdq','lo','hi'])
for arm,step in [('D',450),('D',1000),('B',1000)]:
    values=[]
    for mode in ['native','qdq']:
        rows=[json.loads(s) for s in (root/'paired'/f'{step}-{arm}-{mode}.jsonl').read_text().splitlines()]
        assert [(x['prompt_id'],x['generation']) for x in rows]==[(i,j) for i in ids for j in range(8)]
        assert all(len(x['token_ids'])==x['length'] and (x['terminated'] or x['length']==1024) for x in rows)
        values.append(list(zip(*(metrics(rows[i:i+8]) for i in range(0,1024,8)))))
    for name,a,b in zip(['reward','eos','loop','clean_hit','length','truncated_hit','mixed'],*values):
        rng=random.Random(42)
        delta=[x-y for x,y in zip(a,b)]
        boot=sorted(sum(rng.choices(delta,k=128))/128 for _ in range(10000))
        writer.writerow([arm,step,name,*[round(v,7) for v in (st.mean(a),st.mean(b),st.mean(delta),boot[250],boot[9749])]])
