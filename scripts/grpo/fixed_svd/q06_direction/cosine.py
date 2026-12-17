"""Same QDQ forward, per-question cosine between full parameter gradients."""
import json
import sys
import time
import torch
import direction as d
from replay import BitLinear, Fn, groups, group_inputs, measure, original, split_for_restore

pairs = [('ppu','pro'),('ppu','ppu2'),('pro','pro2'),('ppu','bf'),('pro','bf'),
         ('ppu2','pro2'),('ppu','w'),('ppu','x'),('ppu','g')]


def family(name):
    for label,suffix in [('V','.vlinear.weight'),('R','.warmup_linear.weight'),
                         ('U','.ulinear.weight'),('S','.s')]:
        if name.endswith(suffix):
            return label
    return 'other'


@torch.no_grad()
def compare(a,b):
    assert a.keys()==b.keys()
    parts = {}
    for name,x in a.items():
        y=b[name].float().flatten()
        x=x.float().flatten()
        parts.setdefault(family(name),[]).append(torch.stack([x.dot(x),y.dot(y),x.dot(y)]))
    stats={k:torch.stack(z).sum(0) for k,z in parts.items()}
    stats['all']=torch.stack(list(stats.values())).sum(0)
    out={}
    for k,(x,y,z) in zip(stats,torch.stack(list(stats.values())).double().tolist()):
        out[k]=[z/(x*y)**.5,(max(x+y-2*z,0)/x)**.5]
    return out


def run(rank):
    BitLinear.split=split_for_restore
    selected=groups()[rank::7]
    start=time.monotonic()
    with (d.root/f'cos-{rank}.jsonl').open('x') as f:
        for step in (100,400):
            model=d.load(step)
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            model.train()
            for j,group in enumerate(selected):
                idx=group[0]['idx']
                inp=group_inputs(group)
                grads={}
                row=dict(step=step,idx=idx)
                for mode in ('ppu','pro','ppu2','pro2','bf','w','x','g'):
                    d.mode=mode
                    standard=mode.startswith('ppu')
                    Fn.forward=staticmethod(d.base_forward if standard else d.capture)
                    Fn.backward=staticmethod(d.base_backward if standard else d.backward)
                    d.replay.original=original if standard else d.branch
                    rec,lp=measure(model,inp,mode,4200+idx+int(mode.endswith('2')))
                    if mode=='ppu':
                        ref=lp
                    torch.testing.assert_close(lp,ref,rtol=0,atol=0)
                    grads[mode]={n:p.grad.detach() for n,p in model.named_parameters() if p.grad is not None}
                    row[mode]=rec['norm']
                for a,b in pairs:
                    row[a+'-'+b]=compare(grads[a],grads[b])
                del grads
                print(json.dumps(row,allow_nan=False),file=f,flush=True)
                print(time.strftime('%FT%T'),step,j+1,len(selected),row['ppu-pro']['all'],round(time.monotonic()-start,1),flush=True)
            del model


if __name__=='__main__':
    run(int(sys.argv[1]))
