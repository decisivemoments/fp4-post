"""Pool squared errors and token-weighted KL on the same frozen prefixes."""
import csv
import math
import sys
from statistics import mean


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def total(rows,k):
    return sum(float(r[k]) for r in rows)


w = csv.writer(sys.stdout)
w.writerow('arm step mode clip_ppm max_batch_channel_frac x_rel_l2 y_rel_l2 kl logp_gap embedding_grad_cos'.split())
for arm in 'BD':
    for step in (450,500,600,700,1000):
        layers,models = [read(f'{arm}{step}-{k}.csv') for k in ('local','model')]
        for mode in ('FF','PF','FP','PP','EF','EP'):
            x,y = [[r for r in rows if r['mode']==mode] for rows in (layers,models)]
            assert len(x)==len({(r['batch'],r['layer']) for r in x})==448
            assert len(y)==len({r['batch'] for r in y})==4
            values = [1e6*total(x,'clips')/total(x,'elements'),
                      max(float(r['max_channel_clips'])/int(r['tokens']) for r in x),
                      *[math.sqrt(total(x,k+'err2')/total(x,k+'2')) for k in 'xy'],
                      *[sum(float(r[k])*int(r['tokens']) for r in y)/total(y,'tokens') for k in ('kl','logp_gap')],
                      mean(float(r['embedding_grad_cos']) for r in y)]
            assert all(map(math.isfinite,values))
            w.writerow([arm,step,mode,*values])
