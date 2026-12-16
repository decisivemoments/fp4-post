"""Compare unquantized W-SVD factors at recorded checkpoints, in FP32."""
import csv
from pathlib import Path
import sys
import torch
from safetensors import safe_open


def get(f,k):
    u,s,v,r=[f.get_tensor(k+'.'+e).float() for e in ('ulinear.weight','s','vlinear.weight','warmup_linear.weight')]
    return u,s,v,r,(u*s)@v


def run(root,step):
    def path(n):
        return str(root.parent.parent/f'q17-nothink-fixed-post2-1215/batch-16/train/checkpoint-{n}/model.safetensors')
    rows=[]
    with safe_open(path(100),framework='pt') as a,safe_open(path(step),framework='pt') as b:
        for k in sorted(t[:-2] for t in a.keys() if t.endswith('.s')):
            old=get(a,k)
            new=get(b,k)
            u,s,v,r,l=new
            row=dict(name=k)
            for label,x,y in zip(('u','s','v','res','low','combined'),old+(old[3]+old[4],),new+(r+l,)):
                row[label+'_norm']=float(y.norm())
                row[label+'_delta']=float((y-x).norm()/x.norm())
            row.update(u_orth=float((u.T@u-torch.eye(64)).norm()/8),
                       v_orth=float((v@v.T-torch.eye(64)).norm()/8),
                       cosine=float((r*l).sum()/(r.norm()*l.norm())),
                       cancellation=float((r.norm().square()+l.norm().square())/(r+l).norm().square()))
            rows.append(row)
    assert len(rows)==196
    with (root/f'step-{step}/svd.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    run(Path(sys.argv[1]),int(sys.argv[2]))
