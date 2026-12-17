"""On identical Native inputs separate scale, code, decode and GEMM residuals."""
import csv
from collections import defaultdict
import sys
import time
from pathlib import Path

import torch
from native_pair import Native, panel, condition_fp4_input
from Metis.Metis.native_fp4 import _te_quantizer
from code_only import code_only
from aligned_pair import rounded
from forward_probe import original

totals = defaultdict(list)


def count(label, metric, name, diff):
    totals[label,metric,name].append((diff.sum(),diff.numel()))


def error(label, name, cand, ref):
    totals[label,'rel_l2',name].append(((cand.float()-ref.float()).square().sum(),ref.float().square().sum()))


def unpack(x, label, anchor=False):
    n, k = x.shape
    take = n-int(anchor)
    qt = _te_quantizer(x.device, False)(torch.nn.functional.pad(x, (0,0,0,-n%16)).contiguous())
    fp8 = qt._rowwise_scale_inv.view(torch.uint8)[:n,:k//16].contiguous().view(torch.float8_e4m3fn).float()[...,None]
    raw = qt._rowwise_data.view(torch.uint8)[:n]
    ix = torch.stack([raw&7,(raw>>4)&7],-1).long().view(n,-1,16)
    levels = x.new_tensor([0,.5,1,1.5,2,3,4,6],dtype=torch.float32)
    actual = levels[ix]
    b = x.float().view(n,-1,16)
    peak = b.abs().amax(-1,keepdim=True)
    amax = peak.amax()
    global_scale = amax/2688
    gain = 2688/amax
    decoded = qt.dequantize(dtype=torch.float32)[:take]
    for name, tensor in {
        'old':original(x), 'code':code_only(x), 'rounded':rounded(x)
    }.items():
        error(label,name,tensor[:take],decoded)
    scales = {'base': (peak/6)/((amax/6)/448), 'mul':peak*(gain/6),
              'mul6':(peak*(1/6))*gain, 'div6':(peak/6)*gain,
              'norm':peak*(448/amax), 'post':peak*gain/6, 'postmul':peak*gain*(1/6)}
    for name, s in scales.items():
        count(label,'scale',name,(s.to(torch.float8_e4m3fn).float()!=fp8)[:take])
    # Supplying TE scale bytes prevents scale disagreement from corrupting code tests.
    u = b.abs()
    s = fp8.clamp_min(1e-20)
    cutoffs = x.new_tensor([.25,.75,1.25,1.75,2.5,3.5,5],dtype=torch.float32)
    def test(name, z):
        lo = torch.bucketize(z,cutoffs)
        tie = z == cutoffs[lo.clamp_max(6)]
        idx = lo + ((lo&1).bool() & tie).long()
        idx.masked_fill_(fp8==0,0)
        mismatch = idx!=ix
        count(label,'code',name,mismatch[:take])
        count(label,'outside_boundary',name,(mismatch & ((z-cutoffs[lo.clamp_max(6)]).abs()>2e-6)
              & ((z-cutoffs[(lo-1).clamp_min(0)]).abs()>2e-6))[:take])
        return idx
    test('div',u/(s*global_scale))
    test('inv',u*(s*global_scale).reciprocal())
    test('inv_gain',u*(s*gain.reciprocal()).reciprocal())
    test('gain_div',u*(gain/s))
    test('gain_inv',u*(gain*s.reciprocal()))
    test('premul',u*gain/s)
    test('div_first',(u/s)*gain)
    # Compare existing piecewise implementation with direct midpoint RNE.
    z = (u/(s*global_scale)).clamp_max(6)
    t = z*2
    t = (t-(torch.relu(t-4)/2+torch.relu(t-8)/4)).round()
    t = (t+torch.relu(t-4)+torch.relu(t-6)*2)/2
    t.masked_fill_(fp8==0,0)
    count(label,'code','piecewise',(t!=actual)[:take])
    unscaled = (actual.copysign(b)*fp8).reshape_as(x)[:take]
    error(label,'te_reconstruct',unscaled*global_scale,decoded)
    return decoded,unscaled,global_scale


def compare(m,args,out,stage):
    x = args[0].bfloat16().reshape(-1,m.center.numel())
    a = condition_fp4_input(x-m.center,m.peak)
    dx,ux,gx = unpack(a,stage+'_X',True)
    def project(w, label, pack):
        dw,uw,gw = unpack(w,stage+'_'+label)
        bias = pack[1]
        def post(t):
            return (t.bfloat16().float()+bias).bfloat16()
        y = ux @ uw.T
        return {'decoded':post(dx @ dw.T), 'post_scale':post(y*(gx*gw)),
                'bf16_then_scale':post(y.bfloat16().float()*(gx*gw))}
    ys = project(m.weight,'W',m.rpack)
    if m.split:
        vs = project(m.v,'V',m.vpack)
        for name in ys:
            ys[name] += (vs[name]*m.s) @ m.u.T
    for name, y in ys.items():
        error(stage+'_out',name,y.view_as(out),out)
        count(stage+'_out','mismatch',name,y.view_as(out)!=out)


@torch.no_grad()
def run(root,base,arm,step):
    panel.Projection = Native
    model = panel.load(base,root,arm,step,'native')
    inp = torch.load(root/f'{arm}{step}.pt',weights_only=True,map_location='cpu')
    prompt_len = inp['seq'].shape[1]-inp['valid'].shape[1]
    mask = inp['mask'][:,:prompt_len].cuda()
    seq = inp['seq'].cuda()
    pos = (mask.cumsum(-1)-1).masked_fill(mask==0,1)
    start = time.monotonic()
    def hook(name):
        def capture(m,args,y):
            compare(m,args,y,stage)
            if name.endswith('down_proj'):
                torch.cuda.synchronize()
                print(time.strftime('%FT%T'),stage,name,round(time.monotonic()-start,1),flush=True)
        return capture
    for name,m in model.named_modules():
        if isinstance(m,Native):
            m.register_forward_hook(hook(name))
    stage = 'prefill'
    out = model(input_ids=seq[:,:prompt_len],attention_mask=mask,position_ids=pos,use_cache=True,logits_to_keep=1)
    stage = 'decode'
    model(input_ids=seq[:,prompt_len:prompt_len+1],attention_mask=inp['mask'][:,:prompt_len+1].cuda(),
          position_ids=pos[:,-1:]+1,past_key_values=out.past_key_values,use_cache=True,logits_to_keep=1)
    with (root/f'{arm}{step}-residual.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['operand','metric','variant','layers','numerator','denominator','value'])
        for key, values in sorted(totals.items()):
            assert len(values)==196
            num,den = [sum(v).item() if torch.is_tensor(v[0]) else sum(v) for v in zip(*values)]
            writer.writerow([*key,len(values),num,den,(num/den)**(0.5 if key[1]=='rel_l2' else 1)])


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]))
