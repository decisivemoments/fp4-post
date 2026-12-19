"""CPU-only comparison of BF16 and effective aligned FP4 projection changes."""
import csv
import json
import math
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open


def q(x):
    # Mirror aligned_backward.operand(stochastic=False) including BF16 rounding.
    y = x.view(-1, 16)
    peak = y.abs().amax(-1, keepdim=True)
    amax = peak.amax()
    gain = 2688. / amax.clamp_min(1e-30)
    scale = (peak * (gain * (1/6))).to(torch.float8_e4m3fn).float()
    z = y.abs() * (scale * gain.reciprocal()).clamp_min(1e-30).reciprocal()
    m = ((z > .25).float() + (z >= .75) + (z > 1.25) + (z >= 1.75)) * .5
    m = m + (z > 2.5) + (z >= 3.5) + (z > 5)*2
    return ((m.copysign(y)*scale).bfloat16().float() * (amax/2688)).view_as(x)


def read(stack, path, step):
    assert json.loads((path/'trainer_state.json').read_text())['global_step'] == step
    result = {}
    for f in sorted(path.glob('model*.safetensors')):
        handle = stack.enter_context(safe_open(str(f), framework='pt', device='cpu'))
        for name in handle.keys():
            if name.endswith(('.warmup_linear.weight', '.vlinear.weight')):
                assert name not in result
                result[name] = handle
    assert len(result) == 392
    return result


def metrics(row):
    xx, dx, uu, du, err, changed, n = row
    a, b = math.sqrt(dx/xx), math.sqrt(du/uu)
    return a, b, b/a if a else None, math.sqrt(du/dx) if dx else None, math.sqrt(err/xx), changed/n


def main(folder, label, end):
    root = Path(folder)
    src = root/'batch-64/train'
    last = root/'retained-170' if end == 170 else src
    start = time.monotonic()
    with ExitStack() as stack:
        a = read(stack, src/'checkpoint-100', 100)
        b = read(stack, last/f'checkpoint-{end}', end)
        assert a.keys() == b.keys()
        with open(f'{label}-{end}.csv', 'x') as out:
            writer = csv.writer(out)
            writer.writerow(['arm','name','elements','rel_bf16','rel_fp4','relative_gain',
                             'absolute_gain','initial_error','changed_fraction'])
            for arm, suffix in [('V','.vlinear.weight'), ('R','.warmup_linear.weight')]:
                keys = sorted(k for k in a if k.endswith(suffix))
                assert len(keys) == 196
                total = [0]*7
                for i,k in enumerate(keys,1):
                    x,y = [d[k].get_tensor(k).float() for d in (a,b)]
                    assert x.shape == y.shape and x.shape[1]%16 == 0
                    u,v = q(x),q(y)
                    row = [float(t.square().sum()) for t in (x,y-x,u,v-u,u-x)]
                    row.extend([int((u!=v).sum()),x.numel()])
                    assert all(map(math.isfinite,row))
                    total = [j+l for j,l in zip(total,row)]
                    writer.writerow([arm,k,row[-1],*metrics(row)])
                    if i%28 == 0:
                        elapsed = time.monotonic()-start
                        print(time.strftime('%FT%T'),label,arm,i,196,round(elapsed),
                              's elapsed',flush=True)
                writer.writerow([arm,'total',total[-1],*metrics(total)])
                out.flush()
                print('RESULT',label,end,arm,total[-1],*metrics(total),flush=True)


if __name__ == '__main__':
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
