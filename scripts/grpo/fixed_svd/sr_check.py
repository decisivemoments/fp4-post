"""Statistical TE reference and paired backward SR validation, no optimizer."""
import csv
import sys
import time
from pathlib import Path
import torch
from Metis.Metis.quant import NVFP4BackwardSR as SR, quant_func
from Metis.Metis.bitlinear import LinearLowbitFunction as Fn
from Metis.Metis.native_fp4 import _te_quantizer, condition_fp4_input
from grpo import MetisArgs
import ppu_paired as panel


def capture(root,base):
    model = panel.load(base,root,'D',450,'bf16')
    data = torch.load(root/'D450.pt',map_location='cpu',weights_only=True)
    seq,mask,valid = (data[k].cuda() for k in ('seq','mask','valid'))
    pos = (mask.cumsum(-1)-1).masked_fill(mask==0,1)
    seen = []
    layer = model.model.layers[14].mlp.down_proj
    h = layer.register_forward_hook(lambda m,a,y: seen.append((a[0],y)))
    logits = model(input_ids=seq[:,:-1],attention_mask=mask,position_ids=pos,
                   logits_to_keep=valid.size(1),use_cache=False).logits
    loss = torch.nn.functional.cross_entropy(logits[valid].float(),seq[:,-valid.size(1):][valid])
    x,y = seen[0]
    g, = torch.autograd.grad(loss,y)
    h.remove()
    mu,_,peak = torch.load(root/'kall.pt',map_location='cpu',weights_only=True)['model.layers.14.mlp.down_proj']
    x = condition_fp4_input(x.detach()[mask.bool()]-mu.cuda().bfloat16(),peak.cuda().bfloat16())[:-1]
    g = g[mask.bool()]
    grid = g.new_tensor([0,1/1024,1/512,3/1024,.125,.25,.375,.5,.625,1.75,2.25,3.5,4.5,5,5.5,6])
    return {'G':g[:128,:128].contiguous(),'GT':g[:128,:128].T.contiguous(),
            'XT':x[:128,:128].T.contiguous(),'grid':grid.repeat(128,8)}


@torch.no_grad()
def smoke():
    args = MetisArgs(enable_backward_svd=False,te_backward_sr=True)
    assert quant_func[args.q_backward_outputgrad] is SR and quant_func[args.q_backward_input] is SR
    assert MetisArgs().q_backward_outputgrad=='nvfp4e2m1b'
    Fn.compute_dtype = torch.bfloat16
    Fn.enable_backward_svd = Fn.enable_nv_recipe = Fn.qdq_bf16_backward = False
    Fn.q_backward_outputgrad = SR
    x = torch.randn(2,16,64,device='cuda',dtype=torch.bfloat16)
    w = torch.randn(32,64,device='cuda',dtype=x.dtype)
    assert torch.count_nonzero(SR.quantize_dequantize(torch.zeros_like(x)))==0
    with torch.enable_grad():
        x.requires_grad_()
        w.requires_grad_()
        y = Fn.apply(x,w,None,w.detach(),x.detach())
        g = torch.randn_like(y)
        torch.manual_seed(42)
        y.backward(g)
        torch.manual_seed(42)
        qg = SR.quantize_dequantize(g)
        assert torch.equal(x.grad,qg @ w)
        assert torch.equal(w.grad,qg.flatten(0,1).T @ x.flatten(0,1))
    print('backward smoke OK',flush=True)


@torch.no_grad()
def check(x,mode):
    state = SR.get_scalar(x)
    s,_,amax = state
    lo,step,threshold = SR.interval(x,state)
    prob = threshold/256
    scale = (s*amax)/2688
    ref = (lo+step*prob)*scale*x.reshape(-1,16).sign()
    total = torch.zeros_like(ref)
    upper = torch.zeros_like(prob)
    bad = 0
    decode_bad = 0
    repeat, batches = 128,32
    a = x.repeat(repeat,1)
    if mode=='te':
        quant = _te_quantizer(x.device,True)
        levels = x.new_tensor([0,.5,1,1.5,2,3,4,6],dtype=torch.float32)
    for i in range(batches):
        if mode=='te':
            t = quant(a)
            raw = t._rowwise_data.view(torch.uint8)
            sc = t._rowwise_scale_inv.view(torch.uint8)[:a.size(0),:8].contiguous().view(torch.float8_e4m3fn).float()
            assert torch.equal(sc.reshape(-1,1),s.repeat(repeat,1))
            ix = torch.stack([raw&7,(raw>>4)&7],-1).long()
            code = levels[ix].view_as(a).copysign(a)
            y = t.dequantize(dtype=torch.float32)
            decode_bad += (SR.rquant(code,SR.get_scalar(a))!=y).sum()
        elif mode=='new':
            params = SR.get_scalar(a)
            code = SR.quant(a,params)
            y = SR.rquant(code.float(),params)
        else:
            y = Fn._quantize_wgrad_operand(a,quant_func['nvfp4e2m1b']).float()
        total += y.view(repeat,-1,16).sum(0)
        if mode!='old':
            z = code.abs().view(repeat,-1,16)
            upper += (z>lo).sum(0)
            bad += ((z!=lo)&(z!=lo+step)).sum()
    n = repeat*batches
    ymean = total/n
    error = (ymean-ref).norm()/ref.norm()
    if mode=='old':
        return [float(error),'','','','','','']
    diff = upper/n-prob
    assert not int(bad) and not int(decode_bad)
    assert not torch.count_nonzero(diff[prob==0])
    assert float(diff.abs().max())<.06
    return [float(error),float(diff.mean()),float(diff.square().mean().sqrt()),
            float(diff.abs().max()),int(bad),int(decode_bad),float(upper.view(-1,16)[:,2].mean()/n)]


def run(root,base,pro):
    torch.manual_seed(1217)
    smoke()
    path = root/'samples.pt'
    if pro:
        tensors = capture(root,base)
        torch.save({k:(v.cpu(),SR.get_scalar(v)[0].cpu(),SR.interval(v,SR.get_scalar(v))[2].cpu())
                    for k,v in tensors.items()},path)
    samples = torch.load(path,map_location='cpu',weights_only=True)
    with (root/'sr.csv').open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['device','input','mode','mean_rel_error','prob_bias','prob_rmse','prob_max',
                    'invalid','decode_mismatch','column2_upper'])
        for k,(v,s,p) in samples.items():
            x = v.cuda()
            state = SR.get_scalar(x)
            assert torch.equal(state[0].cpu(),s) and torch.equal(SR.interval(x,state)[2].cpu(),p)
            for mode in (['te','new','old'] if pro else ['new','old']):
                print(time.strftime('%FT%T'),k,mode,flush=True)
                w.writerow(['pro' if pro else 'ppu',k,mode,*check(x,mode)])
                f.flush()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],len(sys.argv)==5)
