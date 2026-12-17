"""D450 paired question bootstrap against default local sa vs default Native."""
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
from zipfile import ZipFile


def load(path):
    rows = [json.loads(s) for s in Path(path).read_text().splitlines()]
    return {(r['mode'],r['case']):r for r in rows}


pro,ppu = map(load,sys.argv[1:3])
path = Path(sys.argv[3])
assert hashlib.sha256(path.read_bytes()).hexdigest()=='92a349585159a5d01b7bba7d7dcfd8e39ad81cb575499485bd502b3464ece88d'
# Read just the Boolean valid mask from the pinned torch archive.
with ZipFile(path) as f:
    valid = f.read('D450/data/2')
assert len(valid)==1024 and set(valid)=={0,1} and sum(valid)==1013
counts = [sum(valid[i:i+64]) for i in range(0,1024,64)]
rng = random.Random(42)
samples = [rng.choices(range(16),k=16) for _ in range(10000)]
sizes = [sum(counts[i] for i in s) for s in samples]


def errors(a,b):
    assert all(len(x[k])==1013 for x in [a,b] for k in ['top','lp'])
    return [[x!=y for x,y in zip(a['top'],b['top'])],
            [abs(x-y) for x,y in zip(a['lp'],b['lp'])]]


out = csv.writer(sys.stdout,lineterminator='\n')
out.writerow(['comparison','mode','case','metric','delta_error','lo','hi','questions_improved'])
for (mode,case),row in ppu.items():
    if case=='restore':
        continue
    ref,base = ('bf16','bf16') if mode=='bf16' else ('native','sa')
    original = errors(pro[ref,'base'],ppu[base,'base'])
    for comparison,key in [('same_settings',case),('vs_pro_default','base')]:
        current = errors(pro[ref,key],row)
        for metric,before,after in zip(['top1_error','logp_gap'],original,current):
            diff = [y-x for x,y in zip(before,after)]
            groups = [sum(diff[sum(counts[:i]):sum(counts[:i+1])]) for i in range(16)]
            boot = sorted(sum(map(groups.__getitem__,s))/n for s,n in zip(samples,sizes))
            out.writerow([comparison,mode,case,metric,sum(diff)/1013,boot[250],boot[9749],sum(d<0 for d in groups)])
