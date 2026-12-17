"""Compare the same 1013 D450 target positions. Optional fresh PPU predictions."""
import csv
import json
from pathlib import Path
from statistics import mean
import sys


def load(path, count):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    result = {(r['mode'],r['case']):r for r in rows}
    assert len(result)==count==len(rows)
    for mode,case in result:
        for k in ('lp','top'):
            assert len(result[mode,case][k])==1013
            assert result[mode,'base'][k]==result[mode,'restore'][k]
    return result


def report(comparison,mode,case,a,b):
    n = sum(x!=y for x,y in zip(a['top'],b['top']))
    gap = mean(abs(x-y) for x,y in zip(a['lp'],b['lp']))
    writer.writerow([comparison,mode,case,1013,n,1-n/1013,gap])


pro = load(sys.argv[1],24)
archived = json.loads(Path(sys.argv[2]).read_text())
assert len(archived['top'])==len(archived['lp'])==1013
writer = csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['comparison','mode','case','tokens','different_top1','top1_match','mean_abs_logp_gap'])
for (mode,case),row in pro.items():
    if case=='restore':
        continue
    if mode in ('bf16','native'):
        report('pro_vs_pro_default',mode,case,pro[mode,'base'],row)
    if mode=='native':
        report('pro_vs_archived_ppu_sa',mode,case,row,archived)
        report('pro_native_vs_sa',mode,case,row,pro['sa',case])
if len(sys.argv)>3:
    ppu = load(sys.argv[3],18)
    for (mode,case),row in ppu.items():
        if case=='restore':
            continue
        ref = 'bf16' if mode=='bf16' else 'native'
        report('same_settings',mode,case,pro[ref,case],row)
        report('vs_pro_default',mode,case,pro[ref,'base'],row)
