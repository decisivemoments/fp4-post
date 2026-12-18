import csv
from collections import defaultdict
from math import sqrt
from statistics import mean
import sys

w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('template ck mode segment tokens clips_ppm worst_channel x_rel_l2 y_rel_l2 layer10_clip277_frac kl logp_gap grad_cos'.split())
for t in ['thinking','nonthinking']:
    for arm in 'BD':
        for step in (450,500,600,700,1000):
            name=f'{t}-{arm}{step}'
            layers=defaultdict(list)
            scores=defaultdict(list)
            with open(name+'-local.csv') as f:
                for r in csv.DictReader(f):
                    layers[r['mode'],r['segment']].append(r)
            with open(name+'-model.csv') as f:
                for r in csv.DictReader(f):
                    scores[r['mode'],r['segment']].append(r)
            for m in 'FF PF FP PP EF EP MF MP QF'.split():
                if m!='QF':
                    assert len(scores[m,'all'])==8
                for seg in ['prompt','early','late']:
                    a=layers[m,seg]
                    if not a and seg=='late':
                        continue
                    assert len(set(x['layer'] for x in a))==112
                    def total(k):
                        return sum(float(x[k]) for x in a)
                    gate=[x for x in a if x['layer']=='model.layers.10.mlp.gate_proj']
                    n=sum(int(x['tokens']) for x in gate)
                    b=scores[m,seg]
                    def avg(k):
                        return sum(float(x[k])*int(x['tokens']) for x in b)/n if b else ''
                    if b:
                        assert sum(int(x['tokens']) for x in b)==n
                    w.writerow([t,arm+str(step),m,seg,n,1e6*total('clips')/total('elements'),
                       max(float(x['max_channel_clips'])/int(x['tokens']) for x in a),
                       sqrt(total('xerr2')/total('x2')),sqrt(total('yerr2')/total('y2')),
                       sum(float(x['channel277_clips']) for x in gate)/n,avg('kl'),avg('logp_gap'),''])
                if m!='QF':
                    w.writerow([t,arm+str(step),m,'all','','','','','','','','',
                                mean(float(x['embedding_grad_cos']) for x in scores[m,'all'])])
