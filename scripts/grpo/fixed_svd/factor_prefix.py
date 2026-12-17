"""Hold prefixes fixed. Change BF16 code selection independently for X, W and V."""
import csv
from pathlib import Path
import sys
import time
import torch
from native_pair import Native, panel, condition_fp4_input, pack_fp4_operand
from code_only import code_only
from aligned_pair import Aligned

baseline = panel.Projection
old = panel.qdq


def factors(mode):
    class Mixed(baseline):
        def __init__(self,state,name,split,calibration):
            super().__init__(state,name,split,None)
            self.calibration = calibration
            self.weight = (code_only if 'W' in mode else old)(self.weight)
            if split:
                self.v = (code_only if 'V' in mode else old)(self.v)
    return Mixed


def simulated(x):
    b = x.float().reshape(-1,16)
    peak = b.abs().amax(-1,keepdim=True)
    unit = (peak.amax()/2688).clamp_min(1e-30)
    scale = ((peak/6)/unit).to(torch.float8_e4m3fn).float()
    z = (b.abs()/(scale*unit).clamp_min(1e-30)).clamp_max(6)
    return encode(b,z,scale).view_as(x),unit


def encode(b,z,scale):
    cuts = b.new_tensor([.25,.75,1.25,1.75,2.5,3.5,5])
    levels = b.new_tensor([0,.5,1,1.5,2,3,4,6])
    lo = torch.bucketize(z,cuts)
    tie = z == cuts[lo.clamp_max(6)]
    idx = lo + ((lo&1).bool() & tie).long()
    return levels[idx].copysign(b)*scale


def te_data(x):
    _,_,g,decoded = pack_fp4_operand(x,decode=True)
    return (decoded[:x.shape[0],:x.shape[1]]/g).bfloat16().float(),g


def after_scale(quantize, dtype):
    class Post(baseline):
        def __init__(self,state,name,split,calibration):
            super().__init__(state,name,split,None)
            self.center,self.peak = calibration
            def pack(w):
                u,g = quantize(w)
                return u.to(dtype),g,(u*g) @ self.center.float()
            self.wpack = pack(self.weight)
            if split:
                self.vpack = pack(self.v)

        def forward(self,x):
            a = condition_fp4_input((x.bfloat16()-self.center).flatten(0,-2),self.peak)
            u,g = quantize(a)
            left = u[:-1].view_as(x).to(dtype)
            def mul(p):
                w,h,bias = p
                prod = (left @ w.T).bfloat16()
                main = (prod.float()*(g*h)).bfloat16()
                return (main.float()+bias).bfloat16()
            y = mul(self.wpack)
            if self.split:
                y += (mul(self.vpack)*self.s) @ self.u.T
            return y
    return Post


@torch.no_grad()
def run(root,base,arm,step):
    inp = torch.load(root/f'{arm}{step}.pt',weights_only=True,map_location='cpu')
    valid, mask, seq = [inp[k].cuda() for k in ('valid','mask','seq')]
    pos = (mask.cumsum(-1)-1).masked_fill(mask==0,1)
    target = seq[:,-valid.size(1):][valid]
    switches = ['X','W','XW'] if arm=='B' else ['X','W','V','XW','XV','WV','XWV']
    modes = [('native',Native),('old',baseline)] + [(m,factors(m)) for m in switches]
    modes += [('code',baseline),('rounded',Aligned),
              ('post32',after_scale(simulated,torch.float32)),('post16',after_scale(simulated,torch.bfloat16)),
              ('te32',after_scale(te_data,torch.float32)),('te16',after_scale(te_data,torch.bfloat16))]
    with (root/f'{arm}{step}-factors.csv').open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['arm','step','mode','tokens','kl','top1_match','abs_logp_gap','logit_mismatch'])
        for mode, cls in modes:
            print(time.strftime('%FT%T'),mode,flush=True)
            panel.Projection = cls
            panel.qdq = code_only if mode=='code' or 'X' in mode else old
            model = panel.load(base,root,arm,step,'native')
            out = model(input_ids=seq[:,:-1],attention_mask=mask,position_ids=pos,
                        logits_to_keep=valid.size(1),use_cache=False)
            logits = out.logits[valid]
            lp = logits.float().log_softmax(-1)
            del model,out
            if mode=='native':
                ref,logit_ref = lp,logits
                continue
            if mode==switches[-1]:
                full = logits
            if mode=='code':
                assert torch.equal(full,logits)
            assert torch.isfinite(lp).all()
            kl = (ref.exp()*(ref-lp)).sum(-1).mean()
            match = (ref.argmax(-1)==lp.argmax(-1)).float().mean()
            gap = (ref-lp).gather(1,target[:,None]).abs().mean()
            w.writerow([arm,step,mode,len(lp),float(kl),float(match),float(gap),
                        float((logits!=logit_ref).float().mean())])
            f.flush()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]))
