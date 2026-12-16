"""Measure changes in effective matrices before/after the same weight QDQ."""
import csv
import sys
from pathlib import Path
import torch
from safetensors import safe_open
from Metis.Metis.quant import Cast2NVFp4e2m1BlockNOSR as Q


def weights(f,k):
    u,s,v,r=[f.get_tensor(k+'.'+e).bfloat16() for e in ('ulinear.weight','s','vlinear.weight','warmup_linear.weight')]
    def merge(a,b):
        return (u.float()*s.float())@a.float()+b.float()
    qv,qr=map(Q.quantize_dequantize,(v,r))
    return merge(v,r),merge(qv,qr),v,r,qv,qr


def run(root,step):
    def path(n):
        return str(root.parent/f'q17-nothink-fixed-post2-1215/batch-16/train/checkpoint-{n}/model.safetensors')
    rows=[]
    with safe_open(path(100),framework='pt') as a,safe_open(path(step),framework='pt') as b:
        for k in sorted(t[:-2] for t in a.keys() if t.endswith('.s')):
            old=weights(a,k)
            new=weights(b,k)
            row=dict(name=k)
            for label,x,y in zip(('combined','qdq','v','res','qv','qres'),old,new):
                row[label+'_diff_sq']=float((y.float()-x.float()).square().sum())
                row[label+'_ref_sq']=float(x.float().square().sum())
                if label not in ('combined','qdq'):
                    row[label+'_changed']=float((x!=y).float().mean())
            for label,w in [('start',old),('end',new)]:
                row[label+'_qerr']=float((w[1]-w[0]).norm()/w[0].norm())
            rows.append(row)
    assert len(rows)==196
    with (root/f'change-{step}.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    run(Path(sys.argv[1]),int(sys.argv[2]))
