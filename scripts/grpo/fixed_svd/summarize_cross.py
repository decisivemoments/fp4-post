"""Compare paired D450 compact predictions, one row per platform and mode."""
import csv
import json
from pathlib import Path
import statistics
import sys

pro, ppu = map(Path,sys.argv[1:])


def read(root, name):
    return json.loads((root/f'{name}.json').read_text())


writer = csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['device','mode','reference','count','top1_match','mean_abs_logp_gap'])
for machine, root in [('pro',pro),('ppu',ppu)]:
    for mode in ['old','rounded']:
        row = read(root,mode)
        for ref in (['native',mode] if machine=='ppu' else ['native']):
            source = read(pro,ref)
            assert all(len(d[k])==1013 for d in (source,row) for k in ('lp','top'))
            top = statistics.mean(a==b for a,b in zip(source['top'],row['top']))
            gap = statistics.mean(abs(a-b) for a,b in zip(source['lp'],row['lp']))
            writer.writerow([machine,mode,'pro_'+ref,1013,top,gap])
