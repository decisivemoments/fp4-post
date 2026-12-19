"""Step-100 check with STE on the operands actually selected by the FP4 forward."""
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch
import direction as d
from Metis.Metis import bitlinear

p = d.p


class ForwardSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, xq, wq, mean, peak, cache):
        # Mirror AlignedLinear's tuple branch. The immutable calibration peak
        # and mean are constants. Keep forward 1x16 codes, never reblock.
        u, scale, correction = wq
        ctx.save_for_backward(x, xq, u, scale, mean, peak)
        product = xq @ u.T
        main = (product.float() * ((peak.float() / 2688) * scale)).bfloat16()
        out = (main.float() + correction).bfloat16()
        return out if bias is None else out + bias

    @staticmethod
    def backward(ctx, grad):
        x, xq, u, scale, mean, peak = ctx.saved_tensors
        g = grad.reshape(-1, grad.shape[-1]).bfloat16()
        dx = ((g @ u).float() * scale).bfloat16().view_as(x)
        dx = dx * ((x - mean).abs() <= peak)
        dw = (g.T @ xq.reshape(-1, xq.shape[-1])).float() * (peak.float()/2688)
        dw = dw + g.float().sum(0).view(-1,1) * mean.float().reshape(1,-1)
        db = g.sum(0) if ctx.needs_input_grad[2] else None
        return dx, dw.bfloat16(), db, None, None, None, None, None


def check():
    # Power-of-two scales and integer operands make this an exact CPU check.
    x = torch.tensor([[[2.,-1.],[0.,1.]]],dtype=torch.bfloat16,requires_grad=True)
    xq = torch.tensor([[[2.,-2.],[0.,2.]]],dtype=x.dtype)
    w = torch.ones(2,2,dtype=x.dtype,requires_grad=True)
    u = torch.tensor([[2.,-2.],[4.,2.]],dtype=x.dtype)
    mu,peak,scale = torch.tensor([0.,-1.]), torch.tensor(1.), torch.tensor(0.5)
    xq=xq*1344
    args=(x,w,None,xq,(u,scale,u.float() @ mu * scale),mu,peak,None)
    y=ForwardSTE.apply(*args)
    assert torch.equal(y,d.ab.AlignedLinear.apply(*args))
    g=torch.tensor([[[1.,2.],[3.,4.]]],dtype=x.dtype)
    y.backward(g)
    assert torch.equal(x.grad,(g.float() @ (u.float()*scale))*((x-mu).abs()<=peak))
    assert torch.equal(w.grad,g[0].float().T @ (xq[0].float()/2688+mu))
    print('STE_CHECK_OK')


def once(model,row):
    a, ref, signature, _ = d.backward(model,row,'A',None)
    with patch.object(bitlinear, 'AlignedLinear', ForwardSTE):
        e, _, sample, _ = d.backward(model,row,'A',ref)
    assert torch.equal(signature,sample)
    ae = d.compare(a,e)
    del a
    b, _, sample, _ = d.backward(model,row,'B',ref)
    assert torch.equal(signature,sample)
    eb = d.compare(e,b)
    model.zero_grad(set_to_none=True)
    return dict(AE=ae,EB=eb)


if __name__=='__main__':
    if sys.argv[1]=='check':
        check()
        sys.exit(0)
    rank=int(sys.argv[1])
    assert torch.cuda.device_count()==1 and p.base.name=='Qwen2.5-Math-7B'
    rows=d.hidden.rows()[rank::3]
    assert len(rows)==14
    model=p.load(100)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.train()
    t=time.monotonic()
    with Path(f'dir-{rank}.jsonl').open('x') as f:
        for j,row in enumerate(rows,1):
            pairs=once(model,row)
            print(json.dumps(dict(step=100,idx=row['idx'],pairs=pairs),allow_nan=False), file=f,flush=True)
            p.log(rank,j,'/14',row['idx'],'AE EB',*[round(pairs[k]['all'][0],4) for k in ('AE','EB')],
                  'peak_MiB',torch.cuda.max_memory_allocated()//2**20,
                  'eta_s',round((time.monotonic()-t)*(14-j)/j))
