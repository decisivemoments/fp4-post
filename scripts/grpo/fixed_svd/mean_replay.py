"""Replay matched D450 prefixes. Layer errors use common BF16 inputs, logits use full Native paths."""
import csv
import json
import sys
import time
from pathlib import Path

import torch
from native_pair import Native, panel, condition_fp4_input, pack_fp4_operand
from Metis.Metis.native_fp4 import NativeFP4LinearFunction as Real, WgradInputCache

root = Path.cwd()
base, arm, step = sys.argv[1:4]
template = sys.argv[4] if len(sys.argv)>4 else None
assert template in (None,'thinking','nonthinking')
step = int(step)
tag = f'{arm}{step}'
load = lambda f: torch.load(f, map_location='cpu', weights_only=True)
profile = load('kall.pt')
stats = load(tag+'.pt')
assert stats['keys'] == sorted(profile)
dims = [profile[k][0].numel() for k in sorted(profile)]
parts = {k:v.split(dims) for k,v in stats.items() if k!='keys'}
if template:
    tag = template+'-'+tag
cal = {}
for j,k in enumerate(sorted(profile)):
    fixed,_,peak = profile[k]
    prev,lo,hi,ema = [parts[q][j] for q in ('mean','low','high','ema90')]
    peak = peak.reshape(())
    # Historical extrema are pre-centering. Recenter them for each candidate mean.
    cal[k] = {}
    for name,m in [('F', fixed),('P',prev),('E',ema)]+([('M',(hi+lo)/2)] if template else []):
        m = m.bfloat16()
        dynamic = torch.maximum((hi-m).abs(),(lo-m).abs()).max()
        for scale,a in [('F',peak),('P',dynamic)]:
            cal[k][name+scale] = (m.cuda(),a.bfloat16().cuda())


def key(name):
    return name.replace('.k_proj','.q_proj').replace('.v_proj','.q_proj').replace('.up_proj','.gate_proj')


class Probe(Native):
    def __init__(self,state,name,split,calibration):
        super().__init__(state,name,split,calibration)
        self.key = key(name)
        self.tag = name
        self.biases = {}
        for mode,(m,_) in cal[self.key].items():
            def bias(w):
                return pack_fp4_operand(w,decode=True)[3][:w.size(0),:w.size(1)] @ m.float()
            self.biases[mode] = (bias(self.weight),bias(self.v) if split else None)

    def set_mode(self,mode):
        self.center,self.peak = cal[self.key][mode]
        w,v = self.biases[mode]
        self.rpack = self.rpack[0],w
        if self.split:
            self.vpack = self.vpack[0],v

    def forward(self,x):
        a = condition_fp4_input((x.detach().bfloat16()-self.center).flatten(0,-2),self.peak)
        shared = (a[:-1],pack_fp4_operand(a),WgradInputCache())
        def mul(w,p):
            return Real.apply(x,w,None,self.center,False,shared,p[0],False,self.peak,p[1])
        y = mul(self.weight,self.rpack)
        if self.split:
            y = y + (mul(self.v,self.vpack)*self.s) @ self.u.T
        return y


modes = ('FF','PF','FP','PP','EF','EP') + (('MF','MP') if template else ())
bf = panel.load(base,root,arm,step,'bf16').requires_grad_(False)
panel.Projection = Probe
model = panel.load(base,root,arm,step,'native').requires_grad_(False)
layers = {n:m for n,m in model.named_modules() if isinstance(m,Probe)}
assert len(layers)==196 and set(cal)<=set(layers)
tok = panel.AutoTokenizer.from_pretrained(base,padding_side='left',local_files_only=True)
data = panel.pq.read_table('data/train-00003-of-00010.parquet',columns=['prompt'])
ids = json.loads(Path('manifest.json').read_text())['panel'][:16]
rows = [json.loads(s) for s in Path(f'{template}.jsonl' if template else 'frozen.jsonl').open()][:128:8]
assert [r['prompt_id'] for r in rows]==ids
start = time.monotonic()
local = []


@torch.no_grad()
def measure(layer,x,y):
    if template:
        # Offline quantile center sees the current batch. Only used in local diagnostics.
        full = x[mask.bool()].float()
        qcenter = torch.quantile(full,full.new_tensor([.01,.99]),dim=0).mean(0).bfloat16()
        for segment,keep in segments.items():
            if not keep.any():
                continue
            a,b = x[keep].contiguous(),y[keep].float()
            for mode in modes+('QF',):
                layer.set_mode('FF' if mode=='QF' else mode)
                if mode=='QF':
                    layer.center=qcenter
                    def repack(w,old):
                        decoded=pack_fp4_operand(w,decode=True)[3][:w.size(0),:w.size(1)]
                        return old[0],decoded@qcenter.float()
                    layer.rpack=repack(layer.weight,layer.rpack)
                    if layer.split:
                        layer.vpack=repack(layer.v,layer.vpack)
                z=a.bfloat16()-layer.center
                clips=(z.abs()>layer.peak).sum(0)
                anchored=condition_fp4_input(z,layer.peak)
                q=pack_fp4_operand(anchored,decode=True)[3][:len(a),:a.size(1)]+layer.center.float()
                pred=Native.forward(layer,a.unsqueeze(0))[0].float()
                local.append((mode,layer.key,torch.stack([clips.sum(),clips.max(),clips[277],
                    (q-a.float()).square().sum(),a.float().square().sum(),(pred-b).square().sum(),
                    b.square().sum(),(q[:,277]-a[:,277].float()).square().sum(),
                    a[:,277].float().square().sum()]).double(),len(a),a.numel(),segment))
        return
    x = x[mask.bool()].contiguous()
    y = y[mask.bool()].float()
    for mode in modes:
        layer.set_mode(mode)
        z = x.bfloat16()-layer.center
        clips = (z.abs()>layer.peak).sum(0)
        anchored = condition_fp4_input(z,layer.peak)
        q = pack_fp4_operand(anchored,decode=True)[3][:len(x),:x.size(1)] + layer.center.float()
        pred = Native.forward(layer,x.unsqueeze(0))[0].float()
        local.append((mode,layer.key,torch.stack([clips.sum(),clips.max(),clips[277],
            (q-x.float()).square().sum(),x.float().square().sum(),(pred-y).square().sum(),
            y.square().sum()]).double(),len(x),x.numel()))


for k in cal:
    bf.get_submodule(k).register_forward_hook(lambda m,args,y,k=k: measure(layers[k],args[0],y))


def forward(net):
    x = net.get_input_embeddings()((seq if template else seq[:,:-1])).detach().requires_grad_(True)
    out = net(inputs_embeds=x,attention_mask=mask,position_ids=pos,use_cache=False,logits_to_keep=width+int(bool(template)))
    lp = out.logits[:,:width][valid].float().log_softmax(-1)
    selected = lp.gather(1,target[:,None]).flatten()
    torch.manual_seed(42+batch)
    grad = torch.autograd.grad(-selected.mean(),x)[0]
    return lp.detach(),selected.detach(),grad.float()[mask.bool()].flatten()


with open(tag+'-local.csv','w') as lf, open(tag+'-model.csv','w') as mf:
    lw,mw = csv.writer(lf),csv.writer(mf)
    lw.writerow('batch mode layer tokens elements clips max_channel_clips channel277_clips xerr2 x2 yerr2 y2'.split()+(['x277err2','x277sq','segment'] if template else []))
    mw.writerow('batch mode tokens kl logp_gap embedding_grad_cos'.split()+(['segment'] if template else []))
    size = 2 if template else 4
    count = 16//size
    for batch in range(count):
        sl = slice(batch*size,batch*size+size)
        prompts = tok.apply_chat_template([data['prompt'][i].as_py() for i in ids[sl]],
            add_generation_prompt=True,**({'enable_thinking':False} if template=='nonthinking' else {}),return_tensors='pt',return_dict=True,padding=True).to('cuda')
        answers = [r['token_ids'][:1024 if template else 256] for r in rows[sl]]
        width = max(map(len,answers))
        ans = torch.tensor([a+[tok.pad_token_id]*(width-len(a)) for a in answers],device='cuda')
        valid = torch.arange(width,device='cuda')[None,:]<ans.new_tensor(list(map(len,answers)))[:,None]
        seq = torch.cat([prompts.input_ids,ans],1)
        mask = torch.cat([prompts.attention_mask,valid.long()],1)[:,:-1].contiguous()
        if template:
            mask=torch.cat([prompts.attention_mask,valid.long()],1)
            prompt_width=prompts.input_ids.size(1)
            col=torch.arange(mask.size(1),device='cuda')-prompt_width
            segments={'prompt':mask.bool()&(col<0),'early':mask.bool()&(col>=0)&(col<256),
                      'late':mask.bool()&(col>=256)}
        pos = (mask.cumsum(-1)-1).masked_fill(mask==0,1)
        target = ans[valid]
        local.clear()
        ref,sel,g = forward(bf)
        assert len(local)==112*((len(modes)+1)*sum(int(v.any()) for v in segments.values()) if template else len(modes))
        values = torch.stack([r[2] for r in local])
        assert torch.isfinite(values).all()
        for (mode,k,_,n,nel,*segment),vs in zip(local,values.tolist()):
            lw.writerow([batch,mode,k,n,nel,*vs,*segment])
        for mode in modes:
            for layer in layers.values():
                layer.set_mode(mode)
            lp,s,h = forward(model)
            v = torch.stack([(ref.exp()*(ref-lp)).sum(-1).mean(),(sel-s).abs().mean(),
                             torch.nn.functional.cosine_similarity(g,h,dim=0)])
            assert torch.isfinite(v).all()
            mw.writerow([batch,mode,len(s),*v.tolist()]+(['all'] if template else []))
            if template:
                early=(torch.arange(width,device='cuda').expand_as(valid)[valid]<256)
                kl=(ref.exp()*(ref-lp)).sum(-1)
                for name,take in [('early',early),('late',~early)]:
                    if take.any():
                        mw.writerow([batch,mode,int(take.sum()),float(kl[take].mean()),
                                     float((sel-s).abs()[take].mean()),'',name])
            del lp,s,h
        del ref,sel,g
        lf.flush()
        mf.flush()
        elapsed = time.monotonic()-start
        print(time.strftime('%FT%T'),tag,batch+1,f'/{count} elapsed',elapsed,'ETA',elapsed*(count-1-batch)/(batch+1),flush=True)
