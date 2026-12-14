"""Frozen W-SVD width sweep on a shared, independently calibrated prompt panel."""
import json
import sys
import time
from pathlib import Path

import torch

from eval_native_fixed_grpo import BitLinear, custom_accuracy_reward, load_eval_model
from fixed_svd import install
from qwen06_step0_panel import MODEL, generate, phase, positions, table, tokenize

ROOT = Path(sys.argv[1])
CK = ROOT/'checkpoint-200'
SOURCE = ROOT/'calibration.pt'
WIDTHS = ('0','16','32','64','all')


@torch.no_grad()
def calibrate():
    # Replay the original step-0 BF16 tokens and template. Only the statistics change with K.
    teacher, _ = load_eval_model(MODEL, None, 'bf16', None)
    out, mask = [x.cuda() for x in torch.load(SOURCE, map_location='cpu', weights_only=True)]
    assert out.shape == mask.shape and len(out) == 256
    stats = {}

    def collect(layer, args):
        x = args[0][live]
        key = layer.key
        total = x.sum(dim=0, dtype=torch.float32)
        lo, hi = x.aminmax(dim=0)
        if key in stats:
            last, low, high = stats[key]
            total += last
            lo, hi = torch.minimum(low, lo), torch.maximum(high, hi)
        stats[key] = total, lo, hi

    for name, layer in teacher.named_modules():
        if name.endswith(('.q_proj','.o_proj','.gate_proj','.down_proj')):
            layer.key = name
            layer.register_forward_pre_hook(collect)
    for i in range(0, len(out), 16):
        m = mask[i:i+16]
        live = m.bool()
        teacher(input_ids=out[i:i+16], attention_mask=m, position_ids=positions(m),
                use_cache=False, logits_to_keep=1)
        print(time.strftime('%FT%T'), 'calibration', i+16, '/', len(out))
    assert len(stats) == 112
    old = torch.load(ROOT/'profile.pt', map_location='cpu', weights_only=True)
    for w in WIDTHS:
        profile = {}
        for name, (total, lo, hi) in stats.items():
            mean = (total / mask.sum()).bfloat16()
            idx = mean.abs().topk(mean.numel() if w == 'all' else int(w)).indices
            mu = torch.zeros_like(mean).scatter_(0, idx, mean[idx])
            raw = torch.maximum(hi.abs(),lo.abs()).max()
            centered = torch.maximum((hi-mu).abs(),(lo-mu).abs()).max()
            profile[name] = (mu.cpu(),raw.cpu(),centered.cpu())
        if w == '64':
            diff = sum(not torch.equal(x,y) for k in profile for x,y in zip(old[k],profile[k]))
            print('K64 tensors differing from training calibration', diff, '/336')
        torch.save(profile, ROOT/f'k{w}.pt')


def load(w):
    assert w in WIDTHS and json.loads((CK/'trainer_state.json').read_text())['global_step'] == 200
    torch.manual_seed(42)
    model, tok = load_eval_model(MODEL, CK, 'moving_mean_64_w_svd', None)
    install(model, BitLinear, 'amax' if w == '0' else 'mean'+w, ROOT/f'k{w}.pt',
            width=w if w == 'all' else int(w))
    return model, tok


@torch.no_grad()
def deep(w, start, dest):
    model, tok = load(w)
    panel = json.loads((ROOT/'manifest.json').read_text())['panel']
    assert len(set(panel)) == len(panel) == 256
    data = table(3)
    begin = time.monotonic()
    with (dest/'answers.partial').open('w') as out:
        for offset in range(start, start+64, 16):
            ids = [i for i in panel[offset:offset+16] for _ in range(8)]
            inputs = tokenize(tok, data, ids)
            _, tokens, valid, ended = generate(model, tok, inputs, 1024, 42+offset)
            rows = [t[m].tolist() for t,m in zip(tokens, valid, strict=True)]
            texts = tok.batch_decode(rows, skip_special_tokens=True)
            scores = custom_accuracy_reward([[{'role':'assistant','content':s}] for s in texts],
                                             [data['solution'][q].as_py() for q in ids])
            assert len(scores) == 128 and set(scores) <= {0,1}
            for i,(t,r) in enumerate(zip(rows,scores,strict=True)):
                assert t[-1] == tok.eos_token_id or len(t)==1024
                out.write(json.dumps(dict(prompt_id=ids[i],generation=i%8,reward=float(r),length=len(t),
                                      terminated=t[-1]==tok.eos_token_id,token_ids=t))+'\n')
            out.flush()
            done = offset+16-start
            elapsed = time.monotonic()-begin
            print(time.strftime('%FT%T'), w, start, f'{done}/64 elapsed={elapsed:.1f}s '
                  f'eta={elapsed*(64-done)/done:.1f}s correct={sum(scores)}')
    (dest/'answers.partial').replace(dest/'answers.jsonl')


def downstream(w, task, dest, batch):
    sys.path.append('/tmp/fp4-evalscope-1.15.1')
    import eval_native_downstream as panel
    graph = panel.generate_with_cuda_graph
    begin = time.monotonic()
    done, total = 0, {'math_500':500,'amc':134}[task]

    def timed(model, generate_fn, *args, **kwargs):
        nonlocal done
        out = graph(model, generate_fn, *args, set_mean_phase=phase, **kwargs)
        done += len(out.sequences)
        elapsed = time.monotonic()-begin
        print(time.strftime('%FT%T'), w, task, f'{done}/{total} elapsed={elapsed:.1f}s '
              f'eta={elapsed*(total-done)/done:.1f}s')
        return out

    panel.load_eval_model = lambda *args: load(w)
    panel.generate_with_cuda_graph = timed
    sys.argv = [sys.argv[0], '--model', str(MODEL), '--checkpoint', str(CK), '--mode', 'svd_k'+w,
                '--calibration', str(ROOT/f'k{w}.pt'), '--datasets', task, '--batch', batch,
                '--dataset-manifest','outputs/assets/thesis-downstream-evalscope-1.15.1/manifest.json',
                '--output',str(dest)]
    panel.main()
    assert done == total


if __name__ == '__main__':
    if sys.argv[2] == 'calibrate':
        calibrate()
    else:
        w, task, dest, batch = sys.argv[2:]
        if task.startswith('deep'):
            deep(w, int(task[4:]), Path(dest))
        else:
            downstream(w, task, Path(dest), batch)
