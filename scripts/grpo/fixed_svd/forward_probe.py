"""Read-only Pro TE comparison on identical Native activations."""
import csv
import json
import sys
import time
from pathlib import Path

import torch
from native_pair import Native, panel, condition_fp4_input
from Metis.Metis.native_fp4 import _te_quantizer
from Metis.Metis.quant import _nvfp4_nosr_quantize_dequantize as original
from qwen_protocol import STOPS, check_tokens, first_completion


def relative(x, ref):
    return (x.float()-ref.float()).norm()/ref.float().norm().clamp_min(1e-20)


def operands(x, key, stats, anchor=False):
    n, k = x.shape
    q = _te_quantizer(x.device, False)(torch.nn.functional.pad(x, (0, 0, 0, -n % 16)).contiguous())
    ref = q.dequantize(dtype=torch.float32)[:n]
    scales = q._rowwise_scale_inv.view(torch.uint8)[:n, :k//16]
    data = q._rowwise_data.view(torch.uint8)[:n]
    codes = torch.stack([data & 15, data >> 4], -1).reshape_as(x)
    levels = x.new_tensor([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
    actual = levels[(codes & 7).long()].copysign(x)
    end = n - int(anchor)
    out = {}
    for variant in ('old', 'fp32', 'rounded'):
        legacy = variant == 'old'
        b = (x if legacy else x.float()).view(n, -1, 16)
        raw = b.abs().amax(-1, keepdim=True)/6
        if legacy:
            raw = raw + 1e-9
        unit = (raw.amax()/448).clamp_min(1e-30)
        fp8 = (raw/unit).to(torch.float8_e4m3fn)
        scale = fp8.to(b.dtype)*unit
        divisor = scale if variant == 'rounded' else raw
        z = (b.abs()/(divisor.clamp_min(1e-30)/2)).clamp_max(12)
        z = (z-(torch.relu(z-4)/2+torch.relu(z-8)/4)).round()
        z = (z+(torch.relu(z-4)+torch.relu(z-6)*2))*b.sign()/2
        y = (z*scale).view_as(x)
        if legacy:
            assert torch.equal(y, original(x))
        stats.append((*key, variant,
                      (fp8.view(torch.uint8)[:end,:,0]!=scales[:end]).float().mean(),
                      (z.view_as(x)[:end]!=actual[:end]).float().mean(),
                      relative(y[:end],ref[:end])))
        out[variant] = y[:end]
    out['te'] = ref[:end]
    return out


def compare(module, args, output, name, stage, stats):
    x = args[0].bfloat16().reshape(-1, module.center.numel())
    a = condition_fp4_input(x-module.center, module.peak)
    xx = operands(a, (stage,name,'X'), stats, True)

    def project(weight, label):
        w = operands(weight, (stage,name,label), stats)
        results = {}
        for mode in ['old','old_split','fp32','rounded','te']:
            key = 'old' if mode == 'old_split' else mode
            left, right = xx[key], w[key]
            if mode == 'old':
                y = (left + module.center) @ right.T
            else:
                main = (left.float() @ right.float().T).bfloat16()
                y = (main.float() + right.float() @ module.center.float()).bfloat16()
            results[mode] = y
        return results

    ys = project(module.weight,'W')
    if module.split:
        vs = project(module.v,'V')
        for key in ys:
            ys[key] += (vs[key]*module.s) @ module.u.T
    for key, y in ys.items():
        stats.append((stage,name,'output',key,None,None,relative(y.reshape_as(output),output)))


@torch.no_grad()
def run(root, base, arm, step):
    tok = panel.AutoTokenizer.from_pretrained(base, padding_side='left', local_files_only=True)
    check_tokens(tok)
    panel.Projection = Native
    model = panel.load(base, root, arm, step, 'native')
    ids = json.loads((root/'manifest.json').read_text())['panel'][:16]
    data = panel.pq.read_table(root/'data/train-00003-of-00010.parquet',columns=['prompt'])
    inputs = tok.apply_chat_template([data['prompt'][i].as_py() for i in ids], tokenize=True,
        return_dict=True, return_tensors='pt', padding=True, enable_thinking=False,
        add_generation_prompt=True).to('cuda')
    assert all(t.endswith('<think>\n\n</think>\n\n') for t in tok.batch_decode(inputs.input_ids))
    # Force both stops and a length-limited control in a mixed batch.
    def force(tokens, scores):
        t = tokens.size(1)-inputs.input_ids.size(1)
        scores.fill_(-torch.inf)
        scores[:,42] = 0
        if t < 2:
            scores[t,42] = -torch.inf
            scores[t,STOPS[t]] = 0
        return scores
    sample = model.generate(**inputs, max_new_tokens=4, do_sample=False, eos_token_id=list(STOPS),
                            pad_token_id=STOPS[1], logits_processor=[force])
    rows = [first_completion(t) for t in sample[:,inputs.input_ids.size(1):].tolist()]
    assert rows[:3] == [[151645],[42,151643],[42]*4]
    print('mixed EOS OK', rows[:3], flush=True)
    stats = []
    start = time.monotonic()
    def hook(name):
        def capture(m, args, y):
            compare(m,args,y,name,stage,stats)
            if name.endswith('down_proj'):
                torch.cuda.synchronize()
                print(time.strftime('%FT%T'), stage,name,round(time.monotonic()-start,1),flush=True)
        return capture
    for name, m in model.named_modules():
        if isinstance(m, Native):
            m.register_forward_hook(hook(name))
    mask = inputs.attention_mask
    pos = (mask.cumsum(-1)-1).masked_fill(mask==0,1)
    stage = 'prefill'
    out = model(input_ids=inputs.input_ids, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1)
    stage = 'decode'
    model(input_ids=out.logits[:,-1:].argmax(-1), attention_mask=torch.cat([mask,torch.ones_like(mask[:,:1])],1),
          position_ids=pos[:,-1:]+1, past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
    with (root/f'{arm}{step}.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['stage','module','operand','variant','scale_diff','code_diff','relative_l2'])
        for row in stats:
            writer.writerow([float(v) if torch.is_tensor(v) else v for v in row])


if __name__ == '__main__':
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]))
