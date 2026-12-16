"""Paired, frozen dL/dlogits replay. No optimizer, no checkpoint writes."""
import json
import os
from pathlib import Path
import sys
import time
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM
from panel import checkpoint, base, align_positions, MetisArgs, replace_model_with_metis, install_fixed_qdq_svd
from replay import BitLinear, Fn, dense, groups, original, split_for_restore

out = Path(os.environ['EXTRA_OUT'])
device = os.environ['BACKEND']
bands = {'L0-4':(0,5),'L5-11':(5,12),'L12-19':(12,20),'L20-27':(20,28)}
policy = 'saved'


def forward(layer, x):
    n = layer.layer_name
    i = int(n.split('.')[2])
    if ':' in policy:
        part, area = policy.split(':')
        if area in bands:
            if not bands[area][0]<=i<bands[area][1]:
                return original(layer,x)
        elif area=='L2mlp' and '.layers.2.mlp.' not in n:
            return original(layer,x)
        elif area in ('down','gate') and not n.endswith(f'.{area}_proj'):
            return original(layer,x)
    else:
        part=policy
    lo,hi = bands.get(policy, (0,0))
    if policy == 'dense' or lo <= i < hi or (policy == 'L2mlp' and '.layers.2.mlp.' in n):
        return dense(layer,x)
    if part == 'X16':
        return layer.ulinear(layer.s*layer.vlinear(x,quantized_input=x)) + layer.warmup_linear(x,quantized_input=x)
    if part in ('W16','V16','R16'):
        xq = layer._get_shared_quantized_input(x)
        xc = (x-layer.qdq_center).clamp(-layer.qdq_peak,layer.qdq_peak)
        def mul(m):
            if (part=='R16' and m is layer.vlinear) or (part=='V16' and m is layer.warmup_linear):
                return m(xc,quantized_input=xq)
            return Fn.apply(xc,m.weight,None,m.weight,xq)
        return layer.ulinear(layer.s*mul(layer.vlinear)) + mul(layer.warmup_linear)
    return original(layer,x)


def load_model(step):
    BitLinear.split = split_for_restore
    BitLinear.forward = forward
    ck = checkpoint(step)
    args = MetisArgs(enable_forward_svd=True,forward_svd_rank=64,enable_activation_svd=False,
                     enable_backward_svd=False,cache_quantized_weight=True)
    args.device = device
    model = AutoModelForCausalLM.from_pretrained(base,local_files_only=True,torch_dtype=torch.bfloat16,
                                                 attn_implementation='sdpa')
    model = replace_model_with_metis(model,args).to(device=device,dtype=torch.bfloat16)
    model.load_state_dict(load_file(str(ck/'model.safetensors')),strict=True)
    install_fixed_qdq_svd(model,ck/'kall.pt')
    model.register_forward_pre_hook(align_positions,with_kwargs=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    assert model.config.attention_dropout == 0
    return model.train()


def pack(g):
    p = g[0]['prompt']
    assert all(x['prompt']==p for x in g)
    n = max(len(x['tokens']) for x in g)
    ids = torch.tensor([p+x['tokens']+[151643]*(n-len(x['tokens'])) for x in g],device=device)
    mask = torch.tensor([[1]*(len(p)+len(x['tokens']))+[0]*(n-len(x['tokens'])) for x in g],device=device)
    rew = torch.tensor([float(x['reward']) for x in g],device=device)
    adv = (rew-rew.mean())/(rew.std()+1e-4)
    return ids,mask,n,adv


def logits(model,x):
    ids,mask,n,_ = x
    return model(input_ids=ids,attention_mask=mask,use_cache=False,logits_to_keep=n+1).logits[:,:-1]


@torch.no_grad()
def score(z,x,grad=False):
    ids,mask,n,adv=x
    live = mask[:,-n:]
    lp=[]
    dz = torch.empty_like(z) if grad else None
    for j,(l,t) in enumerate(zip(z,ids[:,-n:])):
        logp = torch.log_softmax(l.float(),dim=-1)
        lp.append(logp.gather(1,t[:,None]).squeeze(1))
        if grad:
            v=logp.exp()
            v.scatter_add_(1,t[:,None],-torch.ones_like(t[:,None],dtype=v.dtype))
            dz[j].copy_(v*(live[j,:,None]*adv[j]/live.sum()))
    return torch.stack(lp)[live.bool()],dz


def normsq(v):
    return v.norm(dtype=torch.float32).square()


@torch.no_grad()
def stats(model,ref):
    sums={}
    for name,p in model.named_parameters():
        if p.grad is None: continue
        key = name.split('.')[2] if name.startswith('model.layers.') else 'outside'
        v=p.grad.detach()
        if name not in ref:
            assert policy=='dense'
            ref[name]=v
        sums.setdefault(key,[]).append(torch.stack((normsq(v),normsq(v-ref[name]))))
    assert len(sums)==29
    nums=torch.stack([torch.stack(v).sum(0) for v in sums.values()])
    assert nums.isfinite().all()
    total,err=nums.sum(0).sqrt().tolist()
    return dict(norm=total,error=err,layer=dict(zip(sums,nums.sqrt().tolist())))


def run(rank,step):
    global policy
    start=time.monotonic()
    selected=groups()[rank::8]
    dest=out/f'step-{step}/rank-{rank}.jsonl'
    temp=dest.with_suffix('.partial')
    model=load_model(100)
    if step!=100:
        target=load_model(step)
    else:
        target=model
    with temp.open('w') as f:
        for g in selected:
            x=pack(g)
            key=g[0]['idx']
            policy='saved'
            Fn.qdq_bf16_backward=True
            with torch.no_grad():
                _,dz=score(logits(model,x),x,True)
            row=dict(idx=key,step=step,seed=4200+key,dz=float(dz.norm(dtype=torch.float32)))
            ref={}
            from variants import modes
            for policy in modes():
                torch.manual_seed(row['seed'])
                Fn.qdq_bf16_backward=policy!='g4'
                target.zero_grad(set_to_none=True)
                z=logits(target,x)
                lp,natural=score(z,x,policy=='saved')
                if policy=='dense':
                    base_lp=lp
                if policy=='saved':
                    qlp=lp
                    row['dz_current']=float(natural.norm(dtype=torch.float32))
                    row['dz_diff']=float((natural-dz).norm(dtype=torch.float32))
                    if step==100: assert row['dz_diff']==0
                if policy=='g4': torch.testing.assert_close(lp,qlp,rtol=0,atol=0)
                del natural
                z.backward(dz)
                del z
                data=stats(target,ref)
                data['mae']=float((lp-base_lp).abs().mean())
                row[policy]=data
                print(time.strftime('%FT%T'),step,rank,key,policy,data['norm'],data['mae'],
                      'elapsed',round(time.monotonic()-start,1),flush=True)
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
            target.zero_grad(set_to_none=True)
            del ref,dz
    temp.replace(dest)


if __name__=='__main__':
    run(int(sys.argv[1]),int(sys.argv[2]))
