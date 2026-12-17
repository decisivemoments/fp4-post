"""Keep the original QDQ forward and swap only branch backward operands."""
import json
import replay
import sys
import time
import torch
from panel import load, root
from replay import BitLinear, Fn, groups, group_inputs, measure, original, split_for_restore

base_forward = Fn.forward
base_backward = Fn.backward
modes = ('ppu', 'pro', 'w', 'x', 'g', 'bf', 'ppu2', 'pro2')
mode = 'ppu'


def capture(ctx, residual, weight, bias, wq, xq):
    assert bias is None and xq is not None
    out = base_forward(ctx, residual, weight, bias, wq, xq)
    ctx.save_for_backward(xq, wq, bias, residual, weight, center)
    return out


def branch(layer, x):
    global center
    center = layer.qdq_center
    assert center is not None and layer.is_svd_quant
    return original(layer, x)


def sr(a):
    q = Fn.q_backward_outputgrad
    flat = a.contiguous()
    pad = (-flat.size(-1)) % 16
    if pad:
        flat = torch.nn.functional.pad(flat, (0,pad))
    return Fn._quantize_wgrad_operand(flat, q)[..., :a.size(-1)]


def backward(ctx, grad):
    xq, wq, _, residual, w, mu = ctx.saved_tensors
    g = grad.bfloat16().flatten(0,-2)
    x = residual.flatten(0,-2)
    sim = mode.startswith('pro')
    if mode == 'bf':
        dx = g @ w
        dw = g.T @ (x + mu)
    else:
        gr = sr(g)
        wc = Fn.q_forward_weight.quantize_dequantize(w.T.contiguous()).T if sim or mode=='w' else wq
        dx = gr @ wc
        gt = sr(g.T) if sim or mode=='g' else gr.T
        if sim or mode=='x':
            # The native weight gradient packs the centered residual along tokens.
            xt = sr(x.T)
            dw = ((gt @ xt.T).float() + gt.float().sum(1,keepdim=True)*mu.float()).bfloat16()
        else:
            dw = gt @ xq.flatten(0,-2)
    return dx.reshape(xq.shape), dw.float(), None, None, None


def run(rank):
    global mode
    BitLinear.split = split_for_restore
    selected = groups()[rank::8]
    start = time.monotonic()
    steps = [100,200,300,400]
    with (root/f'rows-{rank}.jsonl').open('x') as f:
        for step in steps:
            model = load(step)
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            model.train()
            assert model.config.attention_dropout == 0
            for j,group in enumerate(selected):
                inp = group_inputs(group)
                idx = group[0]['idx']
                row = dict(step=step,idx=idx)
                for mode in modes:
                    standard = mode.startswith('ppu')
                    Fn.forward = staticmethod(base_forward if standard else capture)
                    Fn.backward = staticmethod(base_backward if standard else backward)
                    # measure sets BitLinear.forward to replay.original.
                    replay.original = original if standard else branch
                    rec,lp = measure(model,inp,mode,4200+idx+int(mode.endswith('2')))
                    if mode=='ppu':
                        ref = lp
                    else:
                        torch.testing.assert_close(lp,ref,rtol=0,atol=0)
                    row[mode] = rec['norm']
                    print(time.strftime('%FT%T'),step,rank,j+1,len(selected),mode,row[mode],
                          'elapsed',round(time.monotonic()-start),flush=True)
                print(json.dumps(row,allow_nan=False),file=f,flush=True)
            del model
    print('DONE',rank,flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]))
