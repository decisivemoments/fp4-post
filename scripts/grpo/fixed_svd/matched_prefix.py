"""Pure Torch forward benchmark with explicit rounding order; no TE in Matched."""
import csv
import json
from pathlib import Path
import sys
import time

import torch
from native_pair import Native, panel, condition_fp4_input, pack_fp4_operand
from aligned_pair import Aligned
from code_only import code_only


def components(x):
    b = x.float().reshape(-1,16)
    peak = b.abs().amax(-1,keepdim=True)
    amax = peak.amax()
    # Tensor/tensor division matters here. Python scalar / tensor may use reciprocal.
    gain = amax.new_tensor(2688.)/amax.clamp_min(1e-30)
    fp8 = (peak*(gain*amax.new_tensor(1/6))).to(torch.float8_e4m3fn).float()
    local = fp8*gain.reciprocal()
    z = b.abs()*local.clamp_min(1e-30).reciprocal()
    # Do not compress the interval before rounding. That loses bits at midpoints.
    mag = ((z>.25).float()+(z>=.75)+(z>1.25)+(z>=1.75))*.5
    mag = mag+(z>2.5)+(z>=3.5)+(z>5)*2
    return mag.copysign(b),fp8,amax,gain.reciprocal()


def emulate(x,order):
    codes,s,amax,inv = components(x)
    g = amax/2688
    unscaled = codes*s
    bias_weight = None
    if order is not None:
        bias_weight = {'sa':lambda:codes*((s*amax)/2688),
                       'sm':lambda:codes*((s*amax)*(1/2688)),
                       'ug':lambda:unscaled*g,'ui':lambda:unscaled*inv,
                       'cg':lambda:codes*(s*g),'ci':lambda:codes*(s*inv)}[order]().view_as(x)
    return unscaled.bfloat16().view_as(x),g,bias_weight


class Matched(panel.Projection):
    order = 'sa'

    def __init__(self,state,name,split,calibration):
        super().__init__(state,name,split,None)
        self.center,self.peak = calibration
        def pack(w):
            u,g,d = emulate(w,self.order)
            return u,g,d @ self.center.float()
        self.rpack = pack(self.weight)
        if split:
            self.vpack = pack(self.v)

    def forward(self,x):
        a = condition_fp4_input((x.bfloat16()-self.center).flatten(0,-2),self.peak)
        left,g,_ = emulate(a,None)
        def mul(p):
            w,h,bias = p
            prod = left[:-1] @ w.T
            main = (prod.float()*(g*h)).bfloat16()
            return (main.float()+bias).bfloat16().view(*x.shape[:-1],w.shape[0])
        y = mul(self.rpack)
        if self.split:
            y += (mul(self.vpack)*self.s) @ self.u.T
        return y


@torch.no_grad()
def run(root, base, arm, step, pro):
    inp = torch.load(root/f'{arm}{step}.pt',weights_only=True,map_location='cpu')
    valid,mask,seq = [inp[k].cuda() for k in ('valid','mask','seq')]
    pos = (mask.cumsum(-1)-1).masked_fill(mask==0,1)
    target = seq[:,-valid.size(1):][valid]
    modes = [('native',Native)] if pro else [('code',panel.Projection),('rounded',Aligned)]
    modes += [(k,Matched) for k in ('sa','sm','ug','cg','ui','ci')]
    if pro:
        f = (root/f'{arm}{step}-match.csv').open('w')
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['arm','step','order','tokens','kl','top1','gap','changed','weight_diff','bias_diff','elements'])
    for mode, cls in modes:
        print(time.strftime('%FT%T'),mode,flush=True)
        panel.Projection = cls
        if mode=='code':
            panel.qdq = code_only
        Matched.order = mode
        model = panel.load(base,root,arm,step,'native')
        out = model(input_ids=seq[:,:-1],attention_mask=mask,position_ids=pos,
                    logits_to_keep=valid.size(1),use_cache=False)
        logits = out.logits[valid]
        lp = logits.float().log_softmax(-1)
        assert torch.isfinite(lp).all()
        if not pro:
            (root/f'{mode}.json').write_text(json.dumps(dict(top=lp.argmax(-1).tolist(),
                lp=lp.gather(1,target[:,None]).flatten().tolist())))
        elif mode=='native':
            ref,ref_logits = lp,logits
        else:
            wd,bd,n = 0,0,0
            for m in model.modules():
                if not isinstance(m,Matched):
                    continue
                for weight in ([m.weight,m.v] if m.split else [m.weight]):
                    d = pack_fp4_operand(weight,decode=True)[-1][:weight.size(0)]
                    cand = emulate(weight,mode)[-1]
                    wd += (cand!=d).sum()
                    bd += ((cand @ m.center.float())!=(d @ m.center.float())).sum()
                    n += weight.numel()
            kl = (ref.exp()*(ref-lp)).sum(-1).mean()
            match = (ref.argmax(-1)==lp.argmax(-1)).float().mean()
            gap = (ref-lp).gather(1,target[:,None]).abs().mean()
            w.writerow([arm,step,mode,len(lp),float(kl),float(match),float(gap),
                        int((ref_logits!=logits).any(-1).sum()),int(wd),int(bd),n])
            f.flush()
        del model,out,lp
    if pro:
        f.close()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]),len(sys.argv)==5)
