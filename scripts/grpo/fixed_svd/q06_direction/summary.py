import json
import math
from pathlib import Path
from statistics import median

rows = [json.loads(s) for i in range(8) for s in Path(f'rows-{i}.jsonl').read_text().splitlines()]
steps = [100,200,300,400]
ids = sorted({r['idx'] for r in rows})
assert ids and len(rows)==len(ids)*4
table = {}
for step in steps:
    a = sorted([r for r in rows if r['step']==step],key=lambda r:r['idx'])
    assert [r['idx'] for r in a]==ids
    for mode in ('ppu','pro','w','x','g','bf','ppu2','pro2'):
        vals = [r[mode] for r in a]
        table[mode,step]=vals
        print(step,mode,len(vals),round(math.sqrt(sum(v*v for v in vals)/len(vals)),4),round(median(vals),4))
for mode in ('ppu','pro','w','x','g','bf','ppu2','pro2'):
    ratios=[b/a for a,b in zip(table[mode,100],table[mode,400])]
    print(mode,'increased',sum(r>1 for r in ratios),'median ratio',round(median(ratios),3))
