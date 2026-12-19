"""Aggregate per-question norms and layer energies over the same mixed groups."""
import csv
import json
import math
import statistics
from pathlib import Path

data = {}
seen = set()
for rank in range(8):
    panel = json.loads(Path(f'panel-{rank}.json').read_text())
    assert len(panel) == 8
    for g in panel:
        assert g['idx'] not in seen and len(g['rewards']) == len(g['tokens']) == 8
        seen.add(g['idx'])
        if 0 < sum(g['rewards']) < 8:
            data[g['idx']] = {}
    for line in Path(f'rank-{rank}.jsonl').read_text().splitlines():
        row = json.loads(line)
        key = row['step'], row['mode'], row['fixed']
        rec = data[row['idx']]
        assert key not in rec
        energy = {'total': row['norm']**2}
        for name, value in row['params'].items():
            layer = name.split('.')[2] if name.startswith('model.layers.') else 'other'
            energy[layer] = energy.get(layer, 0) + value**2
        assert math.isclose(sum(energy.values()), 2*energy['total'], rel_tol=1e-4)
        rec[key] = energy
assert len(seen) == 64 and data
with open('summary.csv', 'x') as f:
    w = csv.writer(f)
    w.writerow(['step','mode','fixed_dz','layer','questions','rms','median','max','energy_delta_vs_100'])
    for step in (100,170,200):
        for mode in ('fp4','fp4_repeat','bf16','fp4_bwd16'):
            for fixed in (False,True):
                for layer in ['total','other'] + list(map(str,range(28))):
                    values = [r[step,mode,fixed][layer] for r in data.values()]
                    ref = [r[100,mode,fixed][layer] for r in data.values()]
                    w.writerow([step,mode,fixed,layer,len(data),math.sqrt(statistics.mean(values)),
                                statistics.median(map(math.sqrt,values)),math.sqrt(max(values)),
                                statistics.mean(values)-statistics.mean(ref)])
print('SUMMARY_OK', len(data))
