"""Aggregate paired changes over independent test questions for each frozen weight."""
import csv
import json
import statistics as st
import sys
from pathlib import Path

root, dest = map(Path,sys.argv[1:])
dest.mkdir(parents=True,exist_ok=True)
summary = []
paired = []
for job in ['base-0','amax-200','amax-300','mean64-300','amax-400','mean64-400','amax-450','mean64-450']:
    layers = json.loads((root/f'{job}-layers.json').read_text())
    results = json.loads((root/f'{job}.json').read_text())
    assert 'DONE' in (root/f'{job}.log').read_text()
    for row in results:
        b,w,label = (row[k] for k in ('branch','width','source'))
        groups = [r for r in layers if (r['branch'],r['width'],r['source'])==(b,w,label)]
        assert len(groups)==112
        if label=='static':
            ref=row
        assert (ref['branch'],ref['width'])==(b,w)
        drift=[r['mean_relative']*100 for r in groups]
        peaks=[abs(r['peak_ratio']-1)*100 for r in groups]
        delta=[x-y for x,y in zip(row['per_question'],ref['per_question'])]
        assert len(delta)==64
        m=st.mean(delta)
        h=2*st.stdev(delta)/8
        summary.append(dict(job=job,branch=b,width=w,source=label,
            mean_drift_pct=st.median(drift) if w!='0' else '',
            peak_abs_change_pct=st.median(peaks),peak_abs_p90_pct=sorted(peaks)[100],
            clip_ppm=row['ppm'],kl=row['kl'],delta=m,lo=m-h,hi=m+h,relative_pct=100*m/ref['kl']))
        for i,x in enumerate(row['per_question']):
            paired.append(dict(job=job,branch=b,width=w,source=label,panel_offset=64+i,kl=x))
assert len(summary)==112
for name,rows in [('summary',summary),('questions',paired)]:
    with (dest/f'{name}.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
local=[]
for path in sorted(root.glob('*-local.json')):
    records=json.loads(path.read_text())
    for w in ['0','all','64']:
        if w=='64' and not (path.name.startswith('mean64') or path.name.startswith('amax-200')):
            continue
        metrics={}
        for label in ('static','refresh'):
            v=[r for r in records if r['width']==w and r['source']==label]
            assert len(v)==112
            metrics[label]=(sum(r['sse'] for r in v)/sum(r['energy'] for r in v))**0.5
        local.append(dict(job=v[0]['job'],width=w,**metrics,relative_pct=100*(metrics['refresh']/metrics['static']-1)))
assert len(local)==20
with (dest/'reconstruction.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=local[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(local)
