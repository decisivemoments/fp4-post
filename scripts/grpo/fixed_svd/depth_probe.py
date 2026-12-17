"""Measure how local GEMM discrepancies propagate, keeping TE codes and offsets."""
import csv
from pathlib import Path
import sys
import time

import torch
from native_pair import Native, panel, condition_fp4_input
from factor_prefix import te_data


class Hybrid(Native):
    cutoff = 0

    def __init__(self,state,name,split,calibration):
        super().__init__(state,name,split,calibration)
        self.depth = int(name.split('layers.')[1].split('.')[0])
        self.uw,self.gw = te_data(self.weight)
        self.uw = self.uw.bfloat16()
        if split:
            self.uv,self.gv = te_data(self.v)
            self.uv = self.uv.bfloat16()

    def forward(self,x):
        if self.depth < self.cutoff:
            return super().forward(x)
        a = condition_fp4_input((x.bfloat16()-self.center).flatten(0,-2),self.peak)
        left,g = te_data(a)
        left = left[:-1].bfloat16()
        def mul(w,h,bias):
            prod = left @ w.T
            main = (prod.float()*(g*h)).bfloat16()
            return (main.float()+bias).bfloat16().view(*x.shape[:-1],w.shape[0])
        y = mul(self.uw,self.gw,self.rpack[1])
        if self.split:
            y += (mul(self.uv,self.gv,self.vpack[1])*self.s) @ self.u.T
        return y


@torch.no_grad()
def run(root,base,arm,step):
    panel.Projection = Hybrid
    model = panel.load(base,root,arm,step,'native')
    inp = torch.load(root/f'{arm}{step}.pt',weights_only=True,map_location='cpu')
    valid, mask, seq = [inp[k].cuda() for k in ('valid','mask','seq')]
    pos = (mask.cumsum(-1)-1).masked_fill(mask==0,1)
    with (root/f'{arm}{step}-depth.csv').open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['arm','step','native_layers','kl','top1_match','changed_sequences','max_kl',
                    *[f'h{i}' for i in range(29)]])
        ref = None
        for cutoff in [28,28,0,1,2,4,8,12,16,20,24,26,27]:
            print(time.strftime('%FT%T'),cutoff,flush=True)
            Hybrid.cutoff = cutoff
            out = model(input_ids=seq[:,:-1],attention_mask=mask,position_ids=pos,
                        logits_to_keep=valid.size(1),use_cache=False,output_hidden_states=True)
            lp = out.logits[valid].float().log_softmax(-1)
            if ref is None:
                ref,hidden = lp,out.hidden_states
                continue
            if cutoff==28:
                assert torch.equal(ref,lp)
            kl = (ref.exp()*(ref-lp)).sum(-1)
            match = (ref.argmax(-1)==lp.argmax(-1)).float().mean()
            changed = ((out.hidden_states[-1][:,-valid.size(1):]!=hidden[-1][:,-valid.size(1):]).any(-1)&valid).any(-1)
            errors = [float((x[mask.bool()].float()-y[mask.bool()].float()).norm()/y[mask.bool()].float().norm())
                      for x,y in zip(out.hidden_states,hidden)]
            w.writerow([arm,step,cutoff,float(kl.mean()),float(match),int(changed.sum()),float(kl.max()),*errors])
            f.flush()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]))
