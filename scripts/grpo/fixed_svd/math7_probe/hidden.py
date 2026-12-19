"""Measure the residual stream on the exact fixed-dZ panel from probe.py."""
import json
import os
import sys
import time
from pathlib import Path
import torch
import probe as p

panel = Path(os.environ['PANEL'])
modes = ('fp4','bf16')


def rows():
    full = [r for k in range(8) for r in json.loads((panel/f'panel-{k}.json').read_text())]
    assert len(full)==len({r['idx'] for r in full})==64
    assert all(len(r['tokens'])==len(r['rewards'])==8 for r in full)
    mixed = [r for r in full if 0 < sum(r['rewards']) < 8]
    assert len(mixed)==42
    return sorted(mixed, key=lambda r: len(r['prompt']) + max(map(len,r['tokens'])), reverse=True)


def observe(model, row, mode, dz, step):
    # h[2l] enters layer l, h[2l+1] enters its MLP subblock, h[56] enters final RMSNorm.
    # Register only on the original graph, not checkpoint recomputation.
    seen, norms = set(), {}
    def tap(j):
        def capture(g):
            assert j not in norms
            norms[j] = g.norm(dtype=torch.float32)
        def before(module, args):
            if j not in seen:
                seen.add(j)
                args[0].register_hook(capture)
        return before
    targets = [m for layer in model.model.layers for m in (layer.input_layernorm,layer.post_attention_layernorm)]
    targets.append(model.model.norm)
    assert len(targets)==57
    handles = [m.register_forward_pre_hook(tap(j)) for j,m in enumerate(targets)]
    try:
        rec, ref = p.measure(model,row,mode,dz,step)
        assert len(norms)==57, sorted(set(range(57))-norms.keys())
        g = torch.stack([norms[j] for j in range(57)])
        assert g.isfinite().all() and g.min()>0
        return dict(idx=row['idx'],step=step,mode=mode,h=g.tolist(),param=rec['norm']),ref
    finally:
        for h in handles:
            h.remove()


def run(rank):
    assert torch.cuda.device_count()==1
    batch=rows()[rank::3]
    total=len(batch)*len(p.steps)*len(modes)
    refs={}
    start=time.monotonic()
    with Path(f'hidden-{rank}.jsonl').open('x') as f:
        done=0
        for step in p.steps:
            model=p.load(step)
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            model.train()
            for row in batch:
                for mode in modes:
                    rec,dz=observe(model,row,mode,refs.get(row['idx']),step)
                    if dz is not None:
                        assert step==100 and mode=='fp4'
                        refs[row['idx']]=dz
                    assert row['idx'] in refs
                    print(json.dumps(rec,allow_nan=False),file=f,flush=True)
                    done+=1
                    p.log(rank,done,f'/{total}',step,mode,row['idx'],rec['param'],'eta_s',round((time.monotonic()-start)*(total-done)/done))
            del model
            torch.cuda.empty_cache()
        assert done==total


if __name__=='__main__':
    if sys.argv[1]=='check':
        p.check(True)
        tok, _, ids = p.panel()
        assert {r['idx'] for r in rows()} < set(ids)
        if p.q06:
            old = p.AutoTokenizer.from_pretrained(p.base.parent/'Qwen2.5-Math-7B',local_files_only=True)
            used = sorted({v for r in rows() for a in [r['prompt'],*r['tokens']] for v in a})
            assert tok.convert_ids_to_tokens(used) == old.convert_ids_to_tokens(used)
            print('TOKEN_IDS_OK',len(used))
        print('MIXED_OK 42')
    else:
        run(int(sys.argv[1]))
