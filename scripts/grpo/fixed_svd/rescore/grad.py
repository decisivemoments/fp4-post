"""CPU or PPU frozen G8 backward; combine gradients before measuring each panel norm."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import torch
from panel import (root, checkpoint, AutoModelForCausalLM, MetisArgs, replace_model_with_metis,
                   align_positions, install_fixed_qdq_svd, load_file)
from replay import BitLinear, Fn, split_for_restore
from score import pro, names


def load(size,device='cpu'):
    BitLinear.split=split_for_restore
    if size=='1.7':
        ck=checkpoint(100)
        profile=ck/'kall.pt'
    elif os.environ.get('MATCHED')=='1':
        assert size=='0.6'
        folder=root.parent/'plan2-test-D-off-1216'
        ck=folder/'batch-64/train/checkpoint-100'
        assert json.loads((ck/'trainer_state.json').read_text())['global_step']==100
        assert (ck/'latest').read_text().strip()=='global_step100'
        profile=folder/'kall.pt'
        assert hashlib.sha256(profile.read_bytes()).hexdigest()=='cc5465523afbe95185dd4699e9f4603ca464b8bc21ffb1a2c965d5087284ba29'
    else:
        ck=pro/'D/batch-16-rollout-128/train/checkpoint-450'
        assert json.loads((ck/'trainer_state.json').read_text())['global_step']==450
        profile=pro/'kall.pt'
        assert hashlib.sha256(profile.read_bytes()).hexdigest()=='cc5465523afbe95185dd4699e9f4603ca464b8bc21ffb1a2c965d5087284ba29'
    args=MetisArgs(enable_forward_svd=True,forward_svd_rank=64,enable_activation_svd=False,
                   enable_backward_svd=False,cache_quantized_weight=True)
    args.device=device
    base=Path(os.environ['WORK'])/f'Qwen3-{size}B'
    m=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,torch_dtype=torch.bfloat16,
                                            attn_implementation='sdpa')
    m=replace_model_with_metis(m,args).to(device=device,dtype=torch.bfloat16)
    state=load_file(str(ck/'model.safetensors'))
    if m.config.tie_word_embeddings and 'lm_head.weight' not in state:
        state['lm_head.weight']=state['model.embed_tokens.weight']
    m.load_state_dict(state,strict=True)
    install_fixed_qdq_svd(m,profile)
    m.register_forward_pre_hook(align_positions,with_kwargs=True)
    assert m.config.attention_dropout==0 and not Fn.qdq_bf16_backward
    return m.train()


def worker(rank,size,groups,jobs,acc,lock,threads):
    torch.set_num_threads(threads)
    device='cpu'
    if os.environ.get('PPU_REPLAY')=='1':
        torch.cuda.set_device(rank)
        device='cuda'
    model=load(size,device)
    assert sum(p.numel() for p in model.parameters())==acc.shape[1]
    start=time.monotonic()
    while True:
        item=jobs.get()
        if item is None:break
        j,modes,den=item
        g=groups[j]
        prompt=g[0]['prompt']
        assert all(r['prompt']==prompt for r in g)
        n=max(len(r['tokens']) for r in g)
        ids=torch.tensor([prompt+r['tokens']+[151643]*(n-len(r['tokens'])) for r in g],device=device)
        mask=torch.tensor([[1]*(len(prompt)+len(r['tokens']))+[0]*(n-len(r['tokens'])) for r in g],device=device)
        torch.manual_seed(4200+g[0]['idx'])
        logits=model(input_ids=ids,attention_mask=mask,use_cache=False,logits_to_keep=n+1).logits[:,:-1]
        # Gradient of -adv*log p at detached old logp=current logp. Zero on padding.
        with torch.no_grad():
            dz=torch.empty_like(logits)
            for i,z in enumerate(logits):
                v=z.float().log_softmax(-1).exp_()
                v.scatter_add_(1,ids[i,-n:,None],-torch.ones((n,1),device=device))
                dz[i].copy_(v*mask[i,-n:,None])
            del v
        for k,cols in enumerate(modes):
            rew=torch.tensor([float(r['scores'][cols[0]]) for r in g],device=device)
            adv=(rew-rew.mean())/(rew.std()+1e-4)
            model.zero_grad(set_to_none=True)
            torch.manual_seed(4200+g[0]['idx'])
            logits.backward((dz.float()*(adv/den)[:,None,None]).to(dz.dtype),retain_graph=k<len(modes)-1)
            with torch.no_grad(),lock:
                off=0
                for p in model.parameters():
                    end=off+p.numel()
                    if p.grad is not None:
                        grad=p.grad.reshape(-1).cpu()
                        for col in cols:
                            acc[col,off:end].add_(grad)
                    off=end
            print(time.strftime('%FT%T'),size,rank,j,cols,round(time.monotonic()-start,1),flush=True)
        model.zero_grad(set_to_none=True)
        del logits,z,dz


def run(size,start,count,workers,threads):
    torch.set_num_threads(1)
    groups=json.loads((root/f'{size}.json').read_text())[start:start+count]
    assert len(groups)==count
    if os.environ.get('PPU_REPLAY')=='1':
        assert workers==torch.cuda.device_count()==8
    else:
        assert not torch.cuda.is_available()
    den=sum(len(r['tokens']) for g in groups for r in g)
    specs=[]
    for j,g in enumerate(groups):
        unique={}
        for i in range(3):
            key=tuple(r['scores'][i] for r in g)
            if len(set(key))>1:unique.setdefault(key,[]).append(i)
        if unique:specs.append((j,list(unique.values()),den))
    specs.sort(key=lambda t: -max(len(r['tokens']) for r in groups[t[0]])*(1+len(t[1])))
    model=load(size)
    width=sum(p.numel() for p in model.parameters())
    del model
    acc=torch.zeros(3,width).share_memory_()
    ctx=torch.multiprocessing.get_context('spawn')
    lock=ctx.Lock()
    jobs=ctx.SimpleQueue()
    for job in specs+[None]*workers:jobs.put(job)
    print(time.strftime('%FT%T'),size,'start',start,count,len(specs),den,flush=True)
    torch.multiprocessing.start_processes(worker,(size,groups,jobs,acc,lock,threads),workers,start_method='spawn')
    torch.set_num_threads(threads)
    gram=sum(x.double() @ x.double().T for x in acc.split(2000000,dim=1))
    norms=gram.diag().sqrt()
    assert torch.isfinite(norms).all() and norms.min()>0
    cos=(gram/norms[:,None]/norms[None,:]).tolist()
    result=dict(size=size,start=start,count=count,tokens=den,modes=names,norm=norms.tolist(),cos=cos)
    print(time.strftime('%FT%T'),result,flush=True)
    (root/f'norm-{size}-{start}-{count}.json').write_text(json.dumps(result))


if __name__=='__main__':
    run(sys.argv[1],*map(int,sys.argv[2:]))
