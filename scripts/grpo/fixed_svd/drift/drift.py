"""Frozen replay only. Use disjoint question IDs for calibration and scoring."""
import json
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from convert_bitlinear_to_standard import convert_state_dict
from eval_native_fixed_grpo import BitLinear, MetisArgs, load_eval_model, replace_model_with_metis
from fixed_svd import install
from qwen06_step0_panel import MODEL, positions, table, tokenize

root = Path(sys.argv[1])
job = sys.argv[2]
arm, step = job.split('-')
step = int(step)
base = Path('outputs/grpo/qwen06-fixed-svd-200-450-2026-12-14')
ck = base/arm/'batch-32-rollout-128/train'/f'checkpoint-{step}' if step else None
start = time.monotonic()
torch.manual_seed(42)
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False


def log(*args):
    print(time.strftime('%FT%T'), job, round(time.monotonic()-start, 1), *args, flush=True)


def read(name):
    return torch.load(root/name, map_location='cuda', weights_only=True)


teacher, tok = load_eval_model(MODEL, None, 'bf16', None)
if ck:
    assert json.loads((ck/'trainer_state.json').read_text())['global_step'] == step
    state = load_file(ck/'model.safetensors', device='cuda:0')
    assert sum(k.endswith('.ulinear.weight') for k in state) == 196
    teacher.load_state_dict(convert_state_dict(state, target_dtype=torch.bfloat16, verbose=False), strict=True)
    del state
log('teacher', ck)
old = {w: read(f'k{w}.pt') for w in ['0','all','64']}
keys = list(old['all'])
assert len(keys) == 112
panel = json.loads((root/'manifest.json').read_text())['panel']
assert len(set(panel)) == 256
if ck:
    paths = [base/arm/f'heldout-{step}.jsonl']
else:
    paths = [Path(f'outputs/grpo/qwen06-step0-width-2026-12-15/run1/kbf16-deep{i}/try1/answers.jsonl')
             for i in (0,64)]
rows = [json.loads(line) for path in paths for line in path.open()]
assert [(r['prompt_id'],r['generation']) for r in rows] == [(i,j) for i in panel[:128] for j in range(8)]
data = table(3)


def batches(records):
    for i in range(0,len(records),16):
        batch = records[i:i+16]
        inputs = tokenize(tok, data, [r['prompt_id'] for r in batch])
        answers = [torch.tensor(r['token_ids']) for r in batch]
        lengths = torch.tensor(list(map(len,answers)),device='cuda')
        tokens = torch.nn.utils.rnn.pad_sequence(answers, batch_first=True, padding_value=tok.pad_token_id).cuda()
        mask = torch.arange(tokens.size(1),device='cuda')[None,:] < lengths[:,None]
        scores = inputs.input_ids.size(1)-1 + torch.arange(32,device='cuda')[None,:]*lengths[:,None]//32
        yield torch.cat([inputs.input_ids,tokens],1), torch.cat([inputs.attention_mask,mask],1), scores


def hidden(model, ids, mask):
    return model.model(input_ids=ids, attention_mask=mask, position_ids=positions(mask), use_cache=False).last_hidden_state


def profiles(model, batches):
    stats = {}
    count = 0

    def collect(module, args):
        x = args[0][valid]
        name = module.drift_name
        total = x.sum(0,dtype=torch.float32)
        lo, hi = x.aminmax(dim=0)
        if name in stats:
            last, low, high = stats[name]
            total += last
            lo, hi = torch.minimum(lo,low), torch.maximum(hi,high)
        stats[name] = total, lo, hi

    handles = []
    for name in keys:
        layer = model.get_submodule(name)
        layer.drift_name = name
        handles.append(layer.register_forward_pre_hook(collect))
    for ids, mask, _ in batches:
        valid = mask.bool()
        count += valid.sum()
        hidden(model,ids,mask)
    for h in handles:
        h.remove()
    result = {w:{} for w in old}
    for name,(total,lo,hi) in stats.items():
        mean = (total/count).bfloat16()
        raw = torch.maximum(hi.abs(),lo.abs()).max()
        for w in result:
            idx = mean.abs().topk(mean.numel() if w=='all' else int(w)).indices
            mu = torch.zeros_like(mean).scatter_(0,idx,mean[idx])
            peak = torch.maximum((hi-mu).abs(),(lo-mu).abs()).max()
            result[w][name] = (mu,raw,peak)
    return result


test = list(batches(rows[64*8::8]))
if sys.argv[3:] == ['local']:
    from reconstruct import measure
    measure(root,job,teacher,test,old,read(f'{job}-fresh.pt'),keys,hidden)
    log('local DONE')
    sys.exit(0)
ids, mask = read('calibration.pt')
assert len(ids) == 256
fresh = profiles(teacher, [(ids[i:i+16],mask[i:i+16],None) for i in range(0,256,16)])
if step == 0:
    assert all(torch.equal(x,y) for w in old for k in keys for x,y in zip(old[w][k],fresh[w][k]))
torch.save(fresh,root/f'{job}-fresh.pt')
log('fixed inputs calibrated')
recent = list(batches(rows[:32*8]))
second = list(batches(rows[32*8:64*8]))


def logits(model, batch):
    ids,mask,idx = batch
    h = hidden(model,ids,mask)
    x = h[torch.arange(len(ids),device='cuda')[:,None],idx]
    return model.lm_head(x).float().log_softmax(-1)


refs = [logits(teacher,b) for b in test]
out = []
details = []


def apply(model, profile, w):
    for name,layer in model.named_modules():
        if isinstance(layer,BitLinear):
            k = name.replace('.k_proj','.q_proj').replace('.v_proj','.q_proj').replace('.up_proj','.gate_proj')
            mu,raw,peak = profile[k]
            layer.native_fixed_amax = raw if w=='0' else peak
            layer.native_fixed_mean = None if w=='0' else mu


def evaluate(model, profile, w):
    apply(model,profile,w)
    counts = torch.zeros(2,device='cuda',dtype=torch.long)

    def clip(module,args):
        x = args[0][valid]
        if module.native_fixed_mean is not None:
            x = x - module.native_fixed_mean
        counts[0] += (x.abs()>module.native_fixed_amax).sum()
        counts[1] += x.numel()

    hooks = [model.get_submodule(k).register_forward_pre_hook(clip) for k in keys]
    kl = []
    for b,ref in zip(test,refs):
        valid = b[1].bool()
        hyp = logits(model,b)
        kl.append((ref.exp()*(ref-hyp)).sum(-1).mean(-1))
    for h in hooks:
        h.remove()
    kl = torch.cat(kl)
    assert torch.isfinite(kl).all() and len(kl)==64
    return dict(kl=kl.mean().item(),ppm=1e6*counts[0].item()/counts[1].item(),per_question=kl.tolist())


def run(model, branch, w):
    apply(model,old[w],w)
    one = profiles(model,recent)[w]
    two = profiles(model,second)[w]
    for label,prof in [('static',old[w]),('refresh',fresh[w]),('batch1',one),('batch2',two)]:
        for name in keys:
            mu,_,a = prof[name]
            prev,_,a0 = old[w][name]
            details.append(dict(job=job,branch=branch,width=w,source=label,layer=name,
                mean_relative=((mu.float()-prev.float()).norm()/prev.float().norm().clamp_min(1e-10)).item(),
                peak_ratio=(a.float()/a0.float()).item()))
        metrics = evaluate(model,prof,w)
        out.append(dict(job=job,branch=branch,width=w,source=label,**metrics))
        log(branch,w,label,metrics['kl'],metrics['ppm'])
    (root/f'{job}.json').write_text(json.dumps(out,allow_nan=False))
    (root/f'{job}-layers.json').write_text(json.dumps(details,allow_nan=False))


svd,_ = load_eval_model(MODEL,ck,'moving_mean_64_w_svd',None)
install(svd,BitLinear,'amax',root/'k0.pt',width=0)
for w in ['0','all'] + (['64'] if arm=='mean64' or step==200 else []):
    run(svd,'svd',w)
del svd
if step in (0,200,450):
    args = MetisArgs(native_fp4=True,enable_forward_svd=False,enable_activation_svd=False,
                     enable_backward_svd=False,cache_quantized_weight=False)
    direct = replace_model_with_metis(teacher,args).eval()
    install(direct,BitLinear,'amax',root/'k0.pt',width=0,svd=False)
    for w in ('0','all'):
        run(direct,'direct',w)
log('DONE',len(out))
