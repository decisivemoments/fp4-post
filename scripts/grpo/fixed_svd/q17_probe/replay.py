"""Measure unclipped gradients per fixed mixed-reward question, without an optimizer."""
import json
import sys
import time
import torch
from panel import load, root
from Metis.Metis.bitlinear import LinearLowbit, BitLinear, LinearLowbitFunction as Fn


def split_for_restore(m):
    # Every tensor is immediately overwritten by strict checkpoint loading.
    w = m.warmup_linear
    rank = m.args.forward_svd_rank
    assert rank == 64 and w.bias is None
    kw = dict(bias=False, args=m.args, storage_dtype=m.storage_dtype, compute_dtype=m.compute_dtype)
    m.warmup_linear = LinearLowbit(w.in_features, w.out_features, **kw)
    m.vlinear = LinearLowbit(w.in_features, rank, **kw)
    m.ulinear = torch.nn.Linear(rank, w.out_features, bias=False, dtype=m.storage_dtype)
    m.s = torch.nn.Parameter(torch.empty(rank,dtype=m.storage_dtype))
    m.is_svd_quant = True


def groups():
    mixed = []
    seen = set()
    for rank in range(8):
        rows = json.loads((root/f'panel-{rank}.json').read_text())
        assert len(rows) == 64
        for j in range(0,64,8):
            group = rows[j:j+8]
            assert len({r['idx'] for r in group}) == 1
            idx = group[0]['idx']
            assert idx not in seen
            seen.add(idx)
            if 0 < sum(r['reward'] for r in group) < 8:
                mixed.append(group)
    assert len(seen) == 64 and mixed
    return mixed


def dense(layer, x):
    x = x.bfloat16()
    return layer.ulinear(layer.s * (x @ layer.vlinear.weight.T)) + x @ layer.warmup_linear.weight.T


def group_inputs(group):
    prompt = group[0]['prompt']
    assert all(r['prompt'] == prompt for r in group)
    width = max(len(r['tokens']) for r in group)
    def arr(rows):
        return torch.tensor(rows, device='cuda')
    ids = arr([prompt + r['tokens'] + [151643]*(width-len(r['tokens'])) for r in group])
    mask = arr([[1]*(len(prompt)+len(r['tokens']))+[0]*(width-len(r['tokens'])) for r in group])
    reward = arr([float(r['reward']) for r in group])
    adv = (reward-reward.mean()) / (reward.std()+1e-4)
    return ids, mask, width, adv


def instrument(model, mask, buf):
    handles = []
    def watch(name):
        @torch.no_grad()
        def stat(m, args):
            if name in buf:
                return
            x = args[0][mask.bool()].bfloat16()
            delta = x - m.qdq_center
            drift = x.mean(0,dtype=torch.float32) - m.qdq_center.float()
            buf[name] = torch.stack((drift.square().sum(), m.qdq_center.float().square().sum(),
                                     (delta.abs()>m.qdq_peak).sum(dtype=torch.float32),
                                     x.new_tensor(x.numel(),dtype=torch.float32)))
        return stat
    for n,m in model.named_modules():
        if isinstance(m,BitLinear) and n.endswith(('.q_proj','.o_proj','.gate_proj','.down_proj')):
            handles.append(m.register_forward_pre_hook(watch(n)))
    assert len(handles)==112
    return handles


original = BitLinear.forward


def measure(model, inputs, mode, seed):
    ids, mask, width, adv = inputs
    torch.manual_seed(seed)
    model.zero_grad(set_to_none=True)
    BitLinear.forward = dense if mode == 'bf16' else original
    Fn.qdq_bf16_backward = mode == 'saved'
    buf = {}
    handles = instrument(model, mask, buf) if mode == 'saved' else []
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False,
                   logits_to_keep=width+1).logits[:,:-1]
    for h in handles:
        h.remove()
    # Keep the vocabulary reduction bounded. DAPO-style loss with ratio value one.
    y = ids[:,-width:]
    lp = torch.stack([torch.log_softmax(l.float(),dim=-1).gather(-1,t[:,None]).squeeze(-1)
                      for l,t in zip(logits,y)])
    live = mask[:,-width:]
    loss = -(torch.exp(lp-lp.detach())*adv[:,None]*live).sum()/live.sum()
    loss.backward()
    norms = {n:p.grad.detach().norm(dtype=torch.float32) for n,p in model.named_parameters()
             if p.grad is not None}
    assert len(norms) >= 28*28
    val = torch.stack(list(norms.values()))
    assert val.isfinite().all() and val.norm() > 0
    act = dict(zip(buf,torch.stack(list(buf.values())).tolist())) if buf else {}
    return dict(norm=float(val.norm()), params=dict(zip(norms,val.tolist())), activation=act), lp.detach()[live.bool()].cpu()


def run(rank, step):
    start = time.monotonic()
    selected = groups()[rank::8]
    dest = root/f'step-{step}/rank-{rank}.jsonl'
    tmp = dest.with_suffix('.partial')
    if selected:
        BitLinear.split = split_for_restore
        model = load(step)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.train()
        assert model.config.attention_dropout == 0
    with tmp.open('w') as f:
        for j,g in enumerate(selected):
            x = group_inputs(g)
            row = dict(idx=g[0]['idx'],step=step,rank=rank,hits=sum(r['reward'] for r in g))
            for mode in ('saved','g4','g4b','bf16'):
                record, lp = measure(model,x,mode,4200+row['idx']+int(mode=='g4b'))
                if mode == 'saved':
                    ref = lp
                elif mode == 'bf16':
                    row['logp_mae'] = float((ref-lp).abs().mean())
                else:
                    torch.testing.assert_close(lp,ref,rtol=0,atol=0)
                row[mode] = record
                print(time.strftime('%FT%T'),step,rank,j+1,len(selected),mode,record['norm'],
                      'elapsed',round(time.monotonic()-start,2),flush=True)
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
    tmp.replace(dest)
    print(time.strftime('%FT%T'),'DONE',step,rank,len(selected))


if __name__ == '__main__':
    run(int(sys.argv[1]),int(sys.argv[2]))
