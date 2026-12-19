"""Compare exact paired gradient vectors with identical FP4 forward and fixed output gradient."""
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F
import hidden
import probe as p

ab = p.ab
native = ab.gradients


def g16(g, residual, weight, mean, cache, need_x=True, need_w=True):
    # Consume the original SR draws to keep residual.T rounding paired with A.
    # Use the same scaled BF16 matrix product and FP32 postscale as in A.
    dx = dw = None
    def unquantized(x):
        ab.operand(x, True)
        return F.pad(x, (0, -x.shape[-1] % 16)), 1., x.float()
    if need_x:
        dx = ab.multiply(unquantized(g), ab.operand(weight.T, False))
    if need_w:
        xt = cache.pack(residual)
        dw = ab.multiply(unquantized(g.T), xt, mean)
    return dx, dw


def backward(model, row, mode, ref):
    # One full BF16 gradient retained between successive pairs D/A, A/B, B/C.
    model.zero_grad(set_to_none=True)
    ids, mask, n, adv = p.inputs(row)
    torch.manual_seed(4200 + row['idx'] + int(mode == 'D'))
    stream = {}
    handles = []
    def capture(layer):
        def before(module, args):
            def save(grad):
                assert layer not in stream
                stream[layer] = grad.detach()
            args[0].register_hook(save)
        return before
    for i, layer in enumerate(model.model.layers):
        handles.append(layer.input_layernorm.register_forward_pre_hook(capture(i)))
    fn = {'A':native, 'B':p.bwd16, 'C':g16, 'D':native}[mode]
    with patch.object(ab, 'gradients', fn):
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False,
                       logits_to_keep=n+1).logits[:, :-1]
        for handle in handles:
            handle.remove()
        if ref is None:
            ref = p.derivative(logits, ids, mask, n, adv).cpu()
        sample = logits[:, ::64, ::4096].detach().contiguous().clone()
        logits.backward(ref.to('cuda'))
    assert len(stream) == 28
    params = {k:v.grad.detach() for k,v in model.named_parameters()}
    params.update({f'dX.{k}':v for k,v in stream.items()})
    return params, ref, sample, torch.cuda.get_rng_state()


def groups(name):
    if name.startswith('dX.'):
        return [name]
    keys = ['all']
    if name.startswith('model.layers.'):
        i = name.split('.')[2]
        keys.append('layer.'+i)
        for suffix, label in [('.warmup_linear.weight','R'),('.vlinear.weight','V'),
                              ('.ulinear.weight','U'),('.s','S')]:
            if name.endswith(suffix):
                keys.extend([label, label+'.'+i])
                break
    return keys


@torch.no_grad()
def compare(a, b):
    assert a.keys() == b.keys()
    keys, values = [], []
    for k, x in a.items():
        y = b[k]
        keys.append(k)
        # Bound temporary memory for large tied embeddings and LM heads.
        terms = []
        for u,v in zip(x.split(4096),y.split(4096)):
            f = u.float()
            terms.append(torch.stack([(f*v).sum(), (f*f).sum(), (v.float()*v).sum()]))
        values.append(torch.stack(terms).sum(0))
    sums = defaultdict(lambda:[0.,0.,0.])
    for k, row in zip(keys,torch.stack(values).tolist()):
        for key in groups(k):
            for j in range(3):
                sums[key][j] += row[j]
    assert all(k in sums for k in ('R','U','V','S','dX.0','dX.27'))
    result = {}
    for k,(xy,xx,yy) in sums.items():
        assert xx>0 and yy>0 and math.isfinite(xx+yy+xy), (k,xx,yy)
        result[k] = [xy/math.sqrt(xx*yy),math.sqrt(max(0,xx+yy-2*xy)/yy),math.sqrt(xx),math.sqrt(yy)]
    return result


def one(model,row,ref):
    prev = None
    out = {}
    for mode in 'DABC':
        cur,ref,signature,rng = backward(model,row,mode,ref)
        if prev is not None:
            assert torch.equal(signature,prior)
        if mode=='A':
            out['AD']=compare(cur,prev)
            rng_a=rng
        elif mode=='B':
            out['AB']=compare(prev,cur)
        elif mode=='C':
            assert torch.equal(rng_a,rng)
            out['CB']=compare(cur,prev)
        prev,prior=cur,signature
    model.zero_grad(set_to_none=True)
    return out,ref


def run(rank):
    assert torch.cuda.device_count()==1
    batch=hidden.rows()[rank::3]
    total=len(batch)*len(p.steps)
    refs={}
    t=time.monotonic()
    done=0
    with Path(f'dir-{rank}.jsonl').open('x') as f:
        for step in p.steps:
            model=p.load(step)
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            model.train()
            for row in batch:
                i=row['idx']
                assert (step==100)==(i not in refs)
                out,refs[i]=one(model,row,refs.get(i))
                print(json.dumps(dict(step=step,idx=i,pairs=out),allow_nan=False),file=f,flush=True)
                done+=1
                p.log(rank,done,'/',total,step,i,'AB CB AD',
                      *[round(out[k]['all'][0],5) for k in ('AB','CB','AD')],
                      'peak_MiB',torch.cuda.max_memory_allocated()//2**20,
                      'eta_s',round((time.monotonic()-t)*(total-done)/done))
            del model
            torch.cuda.empty_cache()
    assert done==total


if __name__=='__main__':
    run(int(sys.argv[1]))
