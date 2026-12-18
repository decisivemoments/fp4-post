"""Causal estimates on global, token-weighted training observations."""
import csv
import json
import math
import sys
import time
from pathlib import Path

import torch

arm = sys.argv[1]
assert arm in ('B', 'D')
load = lambda f: torch.load(f, map_location='cpu', weights_only=True)
profile = load('kall.pt')
keys = sorted(profile)
ref = torch.cat([profile[k][0].float() for k in keys])
dims = [profile[k][0].numel() for k in keys]
assert len(keys) == 112 and sum(dims) == 200704
peaks = torch.tensor([float(profile[k][2]) for k in keys])
indices = torch.tensor(dims).cumsum(0) - torch.tensor(dims) + 277
ema = {b: ref.clone() for b in (.5, .9, .99)}
prev = ref
start = time.monotonic()
records = []
with open(arm+'-steps.csv','w') as f, open(arm+'-277.csv','w') as g:
    w, h = csv.writer(f), csv.writer(g)
    w.writerow('step tokens clips fixed previous ema50 ema90 ema99'.split())
    h.writerow('step layer clips fixed_peak ref mean low high shift centered_tail range fixed_tail prev_tail direction_shift direction_tail'.split())
    for i in range(1,1001):
        if i in (1,451):
            folder = Path('initial' if i==1 else 'resume'+arm)/arm/'batch-16-rollout-128/train/activation_stats'
            records.extend(json.loads(line) for line in (folder/'steps.jsonl').read_text().splitlines())
        row = records[i-1]
        r = load(folder/f'step-{i:03d}-rank0.pt')
        assert r['keys']==keys and r['dims']==dims and row['step']==i and row['weight_step']==i-1
        n = int(r['token_counts'].sum())
        assert n==row['prompt_tokens']+row['answer_tokens'] and int(r['clipped'].sum())==row['clipped']
        mu = r['mean'].float()
        energy = mu.square().sum()
        scores = [float(1-(mu-v).square().sum()/energy) for v in (ref,prev,*ema.values())]
        assert all(map(math.isfinite,scores)) and abs(scores[0]-row['retained'])<1e-5
        if row['change'] is not None:
            assert abs(float((mu-prev).norm()/prev.norm())-row['change'])<1e-5
        w.writerow([i,n,row['clipped'],*scores])
        lo,hi = r['low'].float(),r['high'].float()
        for j,key in enumerate(keys):
            if not key.endswith('mlp.gate_proj'):
                continue
            idx = int(indices[j])
            a,b,m,c,p = (float(v[idx]) for v in (lo,hi,mu,ref,prev))
            sign = 1 if b-c>=c-a else -1
            h.writerow([i,key.split('.')[2],int(r['clipped'][j]),float(peaks[j]),c,m,a,b,m-c,
                        max(b-m,m-a),b-a,max(b-c,c-a),max(b-p,p-a),sign*(m-c),b-m if sign==1 else m-a])
        for beta,v in ema.items():
            v.lerp_(mu,1-beta)
        prev = mu
        if i in (450,500,600,700,1000):
            torch.save(dict(mean=mu,low=lo,high=hi,ema90=ema[.9],keys=keys),f'{arm}{i}.pt')
        if i%50==0 or i==1:
            f.flush()
            g.flush()
            elapsed=time.monotonic()-start
            print(time.strftime('%FT%T'),arm,i,'/1000',round(elapsed,1),'s ETA',round(elapsed*(1000-i)/i,1),flush=True)
