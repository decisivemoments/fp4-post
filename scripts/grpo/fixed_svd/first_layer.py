"""Check bitwise identity on the same D450 input, isolating weight and GEMM paths."""
import csv
import hashlib
from pathlib import Path
import sys
import torch
from matched_prefix import Matched, panel, emulate, condition_fp4_input

rows = []


def record(name,x):
    x = x.detach().contiguous().cpu()
    digest = hashlib.sha256(x.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
    rows.append([name,x.numel(),str(x.dtype),digest])


def projection(m,inputs,y,name):
    x = inputs[0]
    record(name+'/input',x)
    a = condition_fp4_input((x.bfloat16()-m.center).flatten(0,-2),m.peak)
    record(name+'/centered',a)
    u,g,_ = emulate(a,None)
    record(name+'/X',u)
    record(name+'/g',g)
    # Repeat with a device-independent exact BF16 grid if actual inputs disagree.
    grid = ((torch.arange(64*m.weight.size(1),device=x.device)%257)-128).reshape(64,-1).bfloat16()/64
    ug,gg,_ = emulate(grid,None)
    record(name+'/grid',ug)
    for label,master,pack in [('W',m.weight,m.rpack),('V',m.v,m.vpack)]:
        w,h,bias = pack
        record(name+'/'+label+'/master',master)
        record(name+'/'+label+'/unscaled',w)
        record(name+'/'+label+'/global',h)
        decoded = emulate(master,'sa')[-1]
        record(name+'/'+label+'/decoded',decoded)
        record(name+'/'+label+'/bias',bias)
        record(name+'/'+label+'/cpu_bias',decoded.cpu() @ m.center.cpu().float())
        record(name+'/'+label+'/grid_mm',ug @ w.T)
        prod = u[:-1] @ w.T
        record(name+'/'+label+'/mm',prod)
        main = (prod.float()*(g*h)).bfloat16()
        record(name+'/'+label+'/main',main)
        record(name+'/'+label+'/corrected',(main.float()+bias).bfloat16())
    record(name+'/output',y)


@torch.no_grad()
def run(root,base):
    torch.set_num_threads(1)
    panel.Projection = Matched
    Matched.order = 'sa'
    model = panel.load(base,root,'D',450,'native')
    inp = torch.load(root/'D450.pt',map_location='cpu',weights_only=True)
    mask, seq = [inp[k].cuda() for k in ('mask','seq')]
    pos = (mask.cumsum(-1)-1).masked_fill(mask==0,1)
    record('seq',seq)
    record('mask',mask)
    record('pos',pos)
    def hook(name):
        def capture(m,inputs,out):
            if isinstance(m,Matched):
                projection(m,inputs,out,name)
            else:
                record(name,out[0] if isinstance(out,tuple) else out)
        return capture
    for name,m in model.named_modules():
        if name=='model.embed_tokens' or (name.startswith('model.layers.0.') and
                (isinstance(m,Matched) or name.endswith(('norm','self_attn','mlp')))):
            m.register_forward_hook(hook(name))
    model(input_ids=seq[:,:-1],attention_mask=mask,position_ids=pos,use_cache=False,logits_to_keep=1)
    assert len({r[0] for r in rows})==len(rows)
    with (root/'first.csv').open('w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['name','n','dtype','sha256'])
        writer.writerows(rows)
    print('checked',len(rows),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
