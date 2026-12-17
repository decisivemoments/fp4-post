"""Replay one Native graph with different backward paths and identical token loss."""
import csv
import os
import sys
import time
from pathlib import Path

import torch
from native_pair import Native, panel, condition_fp4_input, pack_fp4_operand
from Metis.Metis import aligned_backward as sim
from Metis.Metis.native_fp4 import NativeFP4LinearFunction as Real, WgradInputCache
from Metis.Metis.quant import quant_func

mode = 'native'
fixtures = {}
original_operand = sim.operand


def te_operand(x, stochastic, decode=False):
    _,_,g,d = pack_fp4_operand(x,stochastic=stochastic,decode=True)
    d = d[:len(x),:x.shape[1]]
    u = (d/g.clamp_min(1e-30)).bfloat16()
    return u,g,d if decode else None


def replay(ctx,g):
    x,w,mu,raw,peak = ctx.saved_tensors
    grad = g.flatten(0,-2).contiguous()
    if mode=='native' and ctx.tag in ('model.layers.14.self_attn.o_proj','model.layers.14.mlp.down_proj'):
        key = ctx.tag.split('.')[-1]+('_V' if len(w)==64 else '_W')
        if key not in fixtures:
            fixtures[key] = (raw.flatten(0,-2)[-127:].cpu(),grad[-127:].cpu())
    if mode=='native':
        return Real.backward(ctx,g)
    if mode=='old':
        qg = quant_func['nvfp4e2m1b'].quantize_dequantize(grad)
        xq = panel.qdq(condition_fp4_input(x,peak))[:-1]+mu
        dx,dw = qg @ panel.qdq(w),qg.T @ xq
    else:
        dx,dw = sim.gradients(grad,x,w,mu,ctx.wgrad_input_cache.sim)
    dx *= (raw.reshape_as(x)-mu).abs()<=peak
    return (dx.view_as(raw),dw)+(None,)*8


class Replay(Real):
    @staticmethod
    def forward(ctx,*args):
        ctx.tag = args[5][2].tag
        return Real.forward(ctx,*args)

    backward = staticmethod(replay)


class Layer(Native):
    def forward(self,x):
        a = condition_fp4_input((x.detach()-self.center).flatten(0,-2),self.peak)
        packed = pack_fp4_operand(a)
        cache = self.group.setdefault(id(x),WgradInputCache())
        if not hasattr(cache,'sim'):
            cache.sim = sim.TransposeCache()
            cache.tag = self.tag
        def mul(w,p):
            cache.tag = self.tag
            return Replay.apply(x,w,None,self.center,False,(a[:-1],packed,cache),p[0],False,self.peak,p[1])
        low = mul(self.v,self.vpack)
        main = mul(self.weight,self.rpack)
        return main + (low*self.s) @ self.u.T


def score(ref,other):
    values = torch.stack([torch.stack([(a.float()*b.float()).sum(),a.float().square().sum(),
                                       b.float().square().sum(),(a.float()-b.float()).square().sum()])
                          for a,b in zip(ref,other,strict=True)]).double().sum(0)
    dot,aa,bb,dd = values.tolist()
    assert aa>0 and bb>0
    return dot/(aa*bb)**.5, (bb/aa)**.5, (dd/aa)**.5, aa**.5, bb**.5


def run(root,base,trace=None):
    global mode
    panel.Projection = Layer
    model = panel.load(base,root,'D',450,'native')
    groups = {}
    for name,m in list(model.named_modules()):
        if isinstance(m,Layer):
            m.tag = name
            key = name.replace('.k_proj','.q_proj').replace('.v_proj','.q_proj').replace('.up_proj','.gate_proj')
            m.group = groups.setdefault(key,{})
            for k in ('weight','u','s','v'):
                setattr(m,k,torch.nn.Parameter(getattr(m,k)))
    assert len(groups)==112
    params = list(model.named_parameters())
    labels = ['W' if n.endswith('_proj.weight') else n.split('.')[-1] if n.endswith(('.s','.v','.u')) else 'rest'
              for n,_ in params]
    assert labels.count('W')==labels.count('v')==196
    data = torch.load(root/'D450.pt',map_location='cpu',weights_only=True)
    with (root/'model.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['batch','mode','seed','group','cos','norm_ratio','rel_l2','ref_norm','norm'])
        for batch in range(4):
            for group in groups.values():
                group.clear()
            valid,mask,seq = [data[k][4*batch:4*batch+4].cuda() for k in ('valid','mask','seq')]
            pos = (mask.cumsum(-1)-1).masked_fill(mask==0,1)
            out = model(input_ids=seq[:,:-1],attention_mask=mask,position_ids=pos,use_cache=False,
                        logits_to_keep=valid.size(1))
            target = seq[:,-valid.size(1):][valid]
            loss = torch.nn.functional.cross_entropy(out.logits[valid].float(),target)
            print(time.strftime('%FT%T'),batch,'loss',loss.item(),flush=True)
            n = int(os.environ.get("GRAD_REPEATS", "1"))
            cases = [('native',42)]
            cases += [(path,k) for k in range(43,43+n) for path in ('native','old','aligned')]
            cases += [('native',42),('shared_te',42)]
            if trace:
                cases = [(m,42) for m in ('native','shared_te','reset_dx','first_only')]
            for j,(mode,seed) in enumerate(cases):
                sim.operand = te_operand if mode=='shared_te' else original_operand
                if trace:
                    trace.start(batch,mode)
                torch.manual_seed(seed)
                grads = torch.autograd.grad(loss,[p for _,p in params],retain_graph=j+1<len(cases))
                if trace:
                    trace.finish()
                if not j:
                    ref = grads
                    if batch==0:
                        assert len(fixtures)==4
                        torch.save(fixtures,root/'fixtures.pt')
                    continue
                for key in ['all','W','v','u','s','rest']:
                    idx = [i for i,label in enumerate(labels) if key=='all' or key==label]
                    stats = score([ref[i] for i in idx],[grads[i] for i in idx])
                    writer.writerow([batch,mode,seed,key,*stats])
                    if key=='all':
                        print(time.strftime('%FT%T'),batch,mode,seed,stats,flush=True)
                f.flush()
                del grads
            del ref,loss,out


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
