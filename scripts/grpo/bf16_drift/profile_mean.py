"""Offline BF16 activation profiles. No quantization or training."""
import json
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

start = time.monotonic()
root = Path(__file__).resolve().parent
torch.set_grad_enabled(False)


def log(*msg):
    print(time.strftime('%FT%T'), round(time.monotonic()-start, 2), *msg, flush=True)


def panel(cache, base, out):
    pad = AutoTokenizer.from_pretrained(base, local_files_only=True).pad_token_id
    if pad is None:
        pad = AutoTokenizer.from_pretrained(base, local_files_only=True).eos_token_id
    rows = {}
    for f in sorted(Path(cache).glob('rank-*-batch-*.pt')):
        p, r, mask = torch.load(f, map_location='cpu', weights_only=True)
        for a, b, m in zip(p, r, mask):
            a = a[a.ne(pad)]
            rows.setdefault(tuple(a.tolist()), torch.cat([a, b[:1024][m[:1024].bool()]]))
    data = list(rows.values())
    random.Random(42).shuffle(data)
    log('unique', len(data), 'pad', pad)
    assert len(data) >= 256
    torch.save(data[:512 if len(data) >= 512 else 256], out)


def profile(model, rows, bs):
    stats = {}
    count = 0

    def collect(name):
        def hook(module, args):
            x = args[0].detach().float()
            v = masks[x.device].unsqueeze(-1)
            x = x.masked_fill(~v, 0).flatten(0, 1)
            s, e = x.sum(0), x.square().sum()
            if name in stats:
                a, b = stats[name]
                s, e = a+s, b+e
            stats[name] = s, e
        return hook

    handles = [m.register_forward_pre_hook(collect(k)) for k, m in model.named_modules()
               if k.endswith(('self_attn.q_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.down_proj'))]
    assert len(handles) == 4*model.config.num_hidden_layers
    rows = sorted(rows, key=len)
    t = time.monotonic()
    for i in range(0, len(rows), bs):
        batch = rows[i:i+bs]
        ids = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True).cuda()
        mask = torch.arange(ids.size(1))[None] < torch.tensor(list(map(len, batch)))[:, None]
        count += int(mask.sum())
        masks = {torch.device('cuda', j): mask.cuda(j) for j in range(torch.cuda.device_count())}
        mask = mask.cuda().long()
        pos = (mask.cumsum(1)-1).masked_fill(mask == 0, 1)
        model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
        done = i+len(batch)
        if done % 64 == 0 or done == len(rows):
            torch.cuda.synchronize()
            log(done, '/', len(rows), 'eta_s', round((time.monotonic()-t)*(len(rows)/done-1)))
    for h in handles:
        h.remove()
    result = {k: (s.cpu()/count, float(e)/count) for k, (s, e) in stats.items()}
    assert all(torch.isfinite(s).all() and 0 < e < float('inf') for s, e in result.values())
    return count, result


if __name__ == '__main__':
    mode, *args = sys.argv[1:]
    if mode == 'panel':
        panel(*args)
        sys.exit()
    data, bs, *jobs = args
    rows = torch.load(data, map_location='cpu', weights_only=True)
    for job in jobs:
        label, path = job.split('=', 1)
        log(label, path)
        state = Path(path)/'trainer_state.json'
        if state.exists():
            assert json.loads(state.read_text())['global_step'] == int(label.split('-')[-1])
        model, info = AutoModel.from_pretrained(
            path, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
            output_loading_info=True, **({'device_map': 'balanced'} if torch.cuda.device_count()>1 else {}))
        assert not info['missing_keys'] and not info['mismatched_keys'], info
        if torch.cuda.device_count() == 1:
            model.cuda()
        model.eval()
        n = len(rows)//2
        profiles = [profile(model, chunk, int(bs)) for chunk in (rows[:n], rows[n:])]
        torch.save(profiles, root/f'{label}.pt')
        log('saved', label, [x[0] for x in profiles])
        del model
        torch.cuda.empty_cache()
