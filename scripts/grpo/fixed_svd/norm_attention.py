"""Fixed D450 teacher forcing. Scope swaps to one forward and check restoration."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
from matched_prefix import panel, Matched, Native


@contextmanager
def change(model, mask, norm, attention):
    original = F.scaled_dot_product_attention
    saved = []
    calls = [0,0]

    def rms(m):
        def forward(x):
            calls[0] += 1
            y = x.cpu().float() if norm=='cpu' else x.float()
            z = y*torch.rsqrt(y.square().mean(-1,keepdim=True)+m.variance_epsilon)
            return z.to(x.device,dtype=x.dtype)*m.weight
        return forward

    def sdpa(query,key,value,attn_mask=None,dropout_p=0.,is_causal=False,scale=None,enable_gqa=False):
        calls[1] += 1
        assert dropout_p==0 and query.size(-2)==key.size(-2)==mask.size(1)
        device = 'cpu' if attention=='cpu' else query.device
        q,k,v = (x.to(device,dtype=torch.float32) for x in (query,key,value))
        if q.size(1)!=k.size(1):
            assert enable_gqa and q.size(1)%k.size(1)==0
            k,v = (x.repeat_interleave(q.size(1)//k.size(1),dim=1) for x in (k,v))
        logits = (q @ k.transpose(-2,-1))*(scale if scale is not None else q.size(-1)**-.5)
        n = mask.size(-1)
        allowed = torch.ones((n,n),device=device,dtype=torch.bool).tril() & mask.to(device).bool()[:,None,:]
        logits.masked_fill_(~allowed[:,None],-torch.inf)
        # Padded queries have no valid keys.
        probs = logits.softmax(-1).nan_to_num()
        return (probs @ v).to(query.device,dtype=query.dtype)

    try:
        if norm:
            for m in model.modules():
                if type(m).__name__.endswith('RMSNorm'):
                    saved.append((m,m.forward))
                    m.forward = rms(m)
            assert len(saved)==113
        if attention:
            F.scaled_dot_product_attention = sdpa
        yield
        assert calls == [113 if norm else 0,28 if attention else 0], calls
    finally:
        for m,fn in saved:
            m.forward = fn
        F.scaled_dot_product_attention = original


@torch.no_grad()
def run(root,base,pro):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    path = root/'D450.pt'
    assert sha256(path.read_bytes()).hexdigest()=='92a349585159a5d01b7bba7d7dcfd8e39ad81cb575499485bd502b3464ece88d'
    data = torch.load(path,map_location='cpu',weights_only=True)
    valid,mask,seq = [data[k].cuda() for k in ('valid','mask','seq')]
    pos = (mask.cumsum(-1)-1).masked_fill(mask==0,1)
    target = seq[:,-valid.size(1):][valid]
    assert len(target)==1013
    offsets = torch.load(root/'offsets.pt',map_location='cpu',weights_only=True)
    cases = [('base',None,None),('norm','cpu',None),('attn',None,'cpu'),
             ('both','cpu','cpu'),('explicit',None,'gpu'),('restore',None,None)]
    modes = [('bf16',panel.Projection),('sa',Matched),('fixed',Matched)]
    if pro:
        modes.append(('native',Native))
    dest = root/'pred.jsonl'
    with dest.open('x') as f:
        for mode,cls in modes:
            panel.Projection=cls
            model=panel.load(base,root,'D',450,'bf16' if mode=='bf16' else 'native')
            if mode=='fixed':
                for name,m in model.named_modules():
                    if isinstance(m,Matched):
                        for key,attr in [('W','rpack'),('V','vpack')]:
                            p = getattr(m,attr)
                            setattr(m,attr,(*p[:-1],offsets[name+'.'+key][0].cuda()))
            for case,norm,attn in cases:
                print(time.strftime('%FT%T'),mode,case,flush=True)
                with change(model,mask,norm,attn):
                    out=model(input_ids=seq[:,:-1],attention_mask=mask,position_ids=pos,
                              use_cache=False,logits_to_keep=valid.size(1))
                lp=out.logits[valid].float().log_softmax(-1)
                assert torch.isfinite(lp).all()
                top=lp.argmax(-1).tolist()
                chosen=lp.gather(1,target[:,None]).flatten().tolist()
                if case=='base':
                    baseline=(top,chosen)
                if case=='restore':
                    assert baseline==(top,chosen)
                f.write(json.dumps(dict(mode=mode,case=case,top=top,lp=chosen))+'\n')
                f.flush()
                del out,lp
            del model


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],len(sys.argv)==5)
