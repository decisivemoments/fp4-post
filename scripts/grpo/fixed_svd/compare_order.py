"""Compare compact PPU outputs with the same Pro Native prefix, without moving full logits."""
from pathlib import Path
import json
import sys
import csv
from statistics import mean

pro, old, current = map(Path,sys.argv[1:])
ref = json.loads((pro/'native.json').read_text())
writer = csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['mode','tokens','top1_match','mean_abs_logp_gap'])
for mode in ('old','code','rounded','ug','cg','ui','ci','sa','sm'):
    row = json.loads(((old if mode=='old' else current)/f'{mode}.json').read_text())
    assert all(len(x[k])==1013 for x in (row,ref) for k in ('lp','top'))
    top = mean(a==b for a,b in zip(ref['top'],row['top']))
    gap = mean(abs(a-b) for a,b in zip(ref['lp'],row['lp']))
    writer.writerow([mode,1013,top,gap])
