"""Compare operation order near FP8/FP4 rounding boundaries against actual TE bytes."""
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
import te_residual as probe
from te_residual import count, condition_fp4_input, _te_quantizer


@triton.jit
def _inverse(x,y,n:tl.constexpr):
    i = tl.program_id(0)*256+tl.arange(0,256)
    v = tl.load(x+i,i<n,1.)
    inv = tl.inline_asm_elementwise("rcp.approx.f32 $0,$1;",constraints="=f,f",args=[v],dtype=tl.float32,
                                    is_pure=True,pack=1)
    tl.store(y+i,inv,i<n)


def fast(x):
    x = x.contiguous()
    y = torch.empty_like(x)
    _inverse[(triton.cdiv(x.numel(),256),)](x,y,x.numel())
    return y


def examine(x,label,anchor=False):
    n,k = x.shape
    end = n-int(anchor)
    q = _te_quantizer(x.device,False)(torch.nn.functional.pad(x,(0,0,0,-n%16)).contiguous())
    s = q._rowwise_scale_inv.view(torch.uint8)[:n,:k//16].contiguous().view(torch.float8_e4m3fn).float()[...,None]
    raw = q._rowwise_data.view(torch.uint8)[:end]
    ix = torch.stack([raw&7,(raw>>4)&7],-1).view(end,-1,16)
    b = x.float().abs().view(n,-1,16)
    peak = b.amax(-1,keepdim=True)
    a = peak.amax()
    c = a.new_tensor(2688.)
    six = a.new_tensor(6.)
    for gname,g in [('rn',c/a),('inv',a.reciprocal()*c),('fast',fast(a)*c)]:
        for name,mult in [('div',g/six),('mul',g*six.reciprocal()),('fast',g*fast(six))]:
            got = (peak*mult).to(torch.float8_e4m3fn).float()
            count(label,'scale',gname+'_'+name,(s!=got)[:end])
        for name,inv in [('recip',g.reciprocal()),('fast',fast(g))]:
            scale = (s*inv).clamp_min(1e-30)
            for method,mult in [('rn',scale.reciprocal()),('fast',fast(scale))]:
                z = (b[:end]*mult[:end]).clamp_max(6)
                # Half-open thresholds implementing round-to-nearest-even.
                idx = ((z>.25).byte()+(z>=.75)+(z>1.25)+(z>=1.75)+(z>2.5)+(z>=3.5)+(z>5))
                idx.masked_fill_(s[:end]==0,0)
                count(label,'code',gname+'_'+name+'_'+method,idx!=ix)


def compare(m,args,out,stage):
    x = args[0].bfloat16().reshape(-1,m.center.numel())
    a = condition_fp4_input(x-m.center,m.peak)
    examine(a,stage+'_X',True)
    if stage=='prefill':
        examine(m.weight,'W')
        if m.split:
            examine(m.v,'V')


if __name__=='__main__':
    root,base,arm,step = sys.argv[1:]
    root = Path(root)
    probe.compare = compare
    probe.run(root,base,arm,int(step))
    (root/f'{arm}{step}-residual.csv').rename(root/f'{arm}{step}-sweep.csv')
