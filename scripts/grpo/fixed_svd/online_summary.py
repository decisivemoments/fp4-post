"""Summarize paired causal estimates and diagnostics of channel 277."""
import csv
from statistics import mean


def read(path):
    with open(path) as f:
        return [{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]


with open('retention.csv','w') as scores, open('channel.csv','w') as channels:
    w,h = csv.writer(scores), csv.writer(channels)
    metrics = ['fixed','previous','ema50','ema90','ema99']
    w.writerow(['arm','start','end',*metrics,'previous_wins'])
    h.writerow(['arm','layer','start','end','n','fixed_exceeds','prev_exceeds','center_exceeds',
                'shift_abs','tail','range','direction_shift','direction_tail','fixed_peak'])
    for arm in 'BD':
        x,y = read(arm+'-steps.csv'),read(arm+'-277.csv')
        assert len(x)==1000 and len(y)==28000
        for first,last in [(1,1000),(2,1000),(1,450),(451,1000),(451,500),(601,645),(628,628),(951,1000)]:
            data = x[first-1:last]
            w.writerow([arm,first,last,*[mean(r[k] for r in data) for k in metrics],
                        sum(r['previous']>r['fixed'] for r in data)])
        for layer in range(28):
            rows = [r for r in y if r['layer']==layer]
            for first,last in [(1,1000),(451,500),(601,645),(628,628),(681,700),(951,1000)]:
                data = rows[first-1:last]
                h.writerow([arm,layer,first,last,len(data),
                            *[sum(r[k]>r['fixed_peak'] for r in data) for k in ('fixed_tail','prev_tail','centered_tail')],
                            mean(abs(r['shift']) for r in data),
                            *[mean(r[k] for r in data) for k in ('centered_tail','range','direction_shift','direction_tail','fixed_peak')]])
