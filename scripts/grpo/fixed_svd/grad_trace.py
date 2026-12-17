"""Locate the first backward divergence on a retained native graph."""
import csv
import os
import sys
from pathlib import Path

import torch
import grad_match as gm
from Metis.Metis import native_fp4 as native

pack = native.pack_fp4_operand
scaled_mm = torch._scaled_mm


def diff(a, b):
    return (a != b).sum()


class Trace:
    def __init__(self, fp):
        self.writer = csv.writer(fp, lineterminator='\n')
        self.writer.writerow('batch mode index tag rng_mismatch G G_bytes Wt_bytes Xt_bytes Gt_bytes scales dx_mm dx dw_mm dw dx_size dw_size'.split())
        self.fp = fp

    def start(self, batch, mode):
        self.batch, self.mode = batch, mode
        self.rows = []
        self.i = 0
        if mode == 'native':
            self.ref = []
            self.inject = None
        gm.pack_fp4_operand = self.record
        native.pack_fp4_operand = self.record
        torch._scaled_mm = self.mm
        gm.sim.operand = self.operand

    def finish(self):
        gm.pack_fp4_operand = pack
        native.pack_fp4_operand = pack
        torch._scaled_mm = scaled_mm
        assert self.i == len(self.ref) == 392
        if self.rows:
            data = torch.stack([torch.stack(row) for _,row in self.rows]).tolist()
            for i, ((tag,_),values) in enumerate(zip(self.rows,data)):
                self.writer.writerow([self.batch,self.mode,i,tag,*values])
            self.fp.flush()

    def record(self, t, *, stochastic=False, decode=False):
        state = torch.cuda.get_rng_state()
        result = pack(t, stochastic=stochastic, decode=decode)
        a,s,g = result[:3]
        # Ignore the uninitialized tail of the 128-row scale tiles.
        k = a.shape[1]*2
        live = s.view(torch.uint8).view(-1,k//64,32,4,4).permute(0,3,2,1,4)
        live = live.reshape(-1,k//16)[:len(t)]
        self.packs.append((state, a.view(torch.uint8), live, g))
        return result

    def operand(self, t, stochastic, decode=False):
        _,_,g,d = self.record(t, stochastic=stochastic, decode=True)
        d = d[:len(t),:t.shape[1]]
        return (d/g.clamp_min(1e-30)).bfloat16(), g, d if decode else None

    def mm(self,*args,**kwargs):
        y = scaled_mm(*args,**kwargs)
        self.products.append(y)
        return y

    def sim_mm(self,left,right,mean=None):
        a,ga,d = left
        b,gb,_ = right
        if os.getenv("STRICT_MM") == "1":
            backend = torch.backends.cuda.matmul
            old = backend.allow_bf16_reduced_precision_reduction
            try:
                backend.allow_bf16_reduced_precision_reduction = False
                y = a @ b.T
            finally:
                backend.allow_bf16_reduced_precision_reduction = old
        else:
            y = a @ b.T
        self.products.append(y)
        z = y.float() * (ga * gb)
        if mean is not None:
            z = z + d.sum(-1,keepdim=True) * mean.float().reshape(1,-1)
        return z.bfloat16()

    def backward(self,ctx,g):
        self.packs, self.products = [], []
        i = self.i
        self.i += 1
        tag = ctx.tag + ('_V' if len(ctx.saved_tensors[1]) == 64 else '_W')
        if self.mode == 'native':
            out = gm.replay(ctx,g)
            self.ref.append((tag,g,out[0],out[1],self.packs,self.products))
            return out
        if self.mode == 'first_only':
            out = gm.Real.backward(ctx,g)
            if self.inject is not None and self.inject[0] == i:
                print('first_only injection',i,tag,flush=True)
                return (self.inject[1],)+out[1:]
            return out
        out = gm.replay(ctx,g)
        name,grad,dx,dw,packs,products = self.ref[i]
        assert tag == name and len(packs) == len(self.packs)
        rng = 0
        counts = []
        scales = 0
        for (state,a,s,u),(state2,b,t,v) in zip(packs,self.packs):
            rng += int(not torch.equal(state,state2))
            counts.append(diff(a,b))
            scales = scales + diff(s,t) + diff(u,v)
        to_gpu = lambda v: g.new_tensor(v,dtype=torch.long)
        if len(counts)==3:
            counts.insert(2,to_gpu(0))
        raw = [diff(x[:len(y),:y.size(1)],y) for x,y in zip(products,self.products)]
        self.rows.append((tag,[to_gpu(rng),diff(grad,g),*counts,scales,raw[0],diff(dx,out[0]),
                               raw[1],diff(dw,out[1]),to_gpu(dx.numel()),to_gpu(dw.numel())]))
        if self.mode == 'reset_dx':
            return (dx,)+out[1:]
        if self.inject is None and not torch.equal(dx,out[0]):
            self.inject = i,out[0]
        return out


if __name__=='__main__':
    root = Path(sys.argv[1])
    with (root/'trace.csv').open('w') as fp:
        trace = Trace(fp)
        gm.Replay.backward = staticmethod(trace.backward)

        gm.sim.multiply = trace.sim_mm
        gm.run(root,sys.argv[2],trace)
