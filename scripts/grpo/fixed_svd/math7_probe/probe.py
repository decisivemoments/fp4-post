"""Read-only Math-7B GRPO diagnostics. Run with the training snapshot on PYTHONPATH."""
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pyarrow.parquet as pq
import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from boxed_guard import CAL, check_file, check_reward, validate
from grpo import MetisArgs, custom_accuracy_reward, install_fixed_qdq_svd, replace_model_with_metis
from guard_grpo_checkpoints import signature
from Metis.Metis import aligned_backward as ab
from Metis.Metis.bitlinear import BitLinear, LinearLowbit
from qwen_protocol import align_positions
from rollout_cuda_graph import generate_with_cuda_graph

src = Path(os.environ['SOURCE'])
base = Path(os.environ['BASE'])
out = Path.cwd()
q06 = base.name == 'Qwen3-0.6B'
math15 = base.name == 'Qwen2.5-Math-1.5B'
steps = (100, 200, 400, 1000) if q06 else (100, 200, 400) if math15 else (100, 170, 200)
data_dir = src.parents[1]/'ppu-deepmath-boxed-1216/train-data' if math15 else src.parent/'ppu-deepmath-boxed-1216/train-data' if q06 else src/'train-data'
modes = ('fp4', 'fp4_repeat', 'bf16', 'fp4_bwd16')
profile = src / 'kall.pt'
start = time.monotonic()


def log(*args):
    print(time.strftime('%FT%T'), *args, 'elapsed_s', round(time.monotonic()-start, 1), flush=True)


def checkpoint(step):
    parent = 'retained-170' if step == 170 else 'batch-64/train'
    if q06 and step == 1000:
        parent = "resume950/train"
    path = src / parent / f'checkpoint-{step}'
    assert signature(path, step, 8), path
    return path


def split(layer):
    # Keep the checkpoint's residual W and Q/K/V biases. No fresh SVD.
    w = layer.warmup_linear
    layer.warmup_linear = LinearLowbit(w.in_features, w.out_features, bias=w.bias is not None,
                                      args=layer.args, storage_dtype=torch.bfloat16,
                                      compute_dtype=torch.bfloat16)
    layer.vlinear = LinearLowbit(w.in_features, 64, bias=False, args=layer.args,
                                storage_dtype=torch.bfloat16, compute_dtype=torch.bfloat16)
    layer.ulinear = torch.nn.Linear(64, w.out_features, bias=False, dtype=torch.bfloat16)
    layer.s = torch.nn.Parameter(torch.empty(64, dtype=torch.bfloat16))
    layer.is_svd_quant = True


def load(step, check=False):
    ck = checkpoint(step)
    cfg = AutoConfig.from_pretrained(base, local_files_only=True)
    assert cfg.attention_dropout == 0 and cfg.eos_token_id == (151645 if q06 else 151643)
    args = MetisArgs(enable_activation_svd=False, enable_backward_svd=False,
                     cache_quantized_weight=True, te_backward_sr=True)
    args.device = 'meta'
    with init_empty_weights(), patch.object(BitLinear, 'split', split):
        model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16,
                                                attn_implementation='sdpa')
        model = replace_model_with_metis(model, args)
    expected = model.state_dict()
    index = ck/'model.safetensors.index.json'
    if index.exists():
        idx = json.loads(index.read_text())['weight_map']
    else:
        with safe_open(str(ck/'model.safetensors'), framework='pt', device='cpu') as f:
            idx = {k:'model.safetensors' for k in f.keys()}
    if q06:
        assert cfg.tie_word_embeddings and 'model.embed_tokens.weight' in idx
        if 'lm_head.weight' not in idx:
            del expected['lm_head.weight']
    assert expected.keys() == idx.keys(), list(expected.keys() ^ idx.keys())[:10]
    state = {}
    for shard in sorted(set(idx.values())):
        with safe_open(str(ck/shard), framework='pt', device='cpu') as f:
            assert set(f.keys()) == {k for k,v in idx.items() if v == shard}
            for k in f.keys():
                assert tuple(f.get_slice(k).get_shape()) == tuple(expected[k].shape), k
                if not check:
                    state[k] = f.get_tensor(k).to(device='cuda', dtype=torch.bfloat16)
    if not check:
        if q06:
            emb = state['model.embed_tokens.weight']
            assert torch.equal(state.get('lm_head.weight',emb),emb)
            state['lm_head.weight'] = emb
        model.load_state_dict(state, strict=True, assign=True)
        if q06:
            model.tie_weights()
            assert model.lm_head.weight is model.model.embed_tokens.weight
        model.cuda()
    install_fixed_qdq_svd(model, profile, aligned_backward=True, aligned_forward=True)
    model.register_forward_pre_hook(align_positions, with_kwargs=True)
    log('shape_check' if check else 'loaded', step, len(idx))
    return model.eval()


def panel():
    table = pq.read_table(data_dir/'train.parquet', columns=['prompt','solution'])
    excl = set(json.loads((src/'manifest.json').read_text())['calibration'])
    assert len(excl) == 256 and len(table) == 100435
    ids = random.Random(1219).sample([i for i in range(len(table)) if i not in excl], 64)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side='left')
    if q06:
        from qwen_protocol import check_tokens
        check_tokens(tok)
    else:
        assert tok.eos_token_id == 151643
    return tok, table, ids


def prompts(tok, table, ids):
    assert not q06  # Qwen3 only replays the saved Math panel.
    x = tok.apply_chat_template([table['prompt'][i].as_py() for i in ids], tokenize=True,
                                padding=True, add_generation_prompt=True, return_tensors='pt',
                                return_dict=True)
    assert all(t.endswith('<|im_start|>assistant\n') for t in tok.batch_decode(x.input_ids))
    return x


def check(require_all):
    validate(data_dir)
    check_file(src/'manifest.json', 'a008b100f8310778b0a65d3466266bdee910ef419bd8a710ce408ed95dd79270' if q06 else CAL)
    check_file(profile, 'e7f9c62aa6bc606d858766fd9fefbe42da2d07c5379bb0847843cfbbb8232f1f' if q06 else 'd29759b343df1632758a1e31a340e2daf6db8bae7eefe413158f6f755f8ab469' if math15 else '7919ab1ba42d8412f7a70cc67c638b41bf7c30ef222c4ec1bdc492e5dcfa19f6')
    check_reward(custom_accuracy_reward)
    kw = {'attention_mask': torch.tensor([[0,0,1,1],[0,1,1,1]])}
    align_positions(torch.nn.Identity(), (), kw)
    assert kw['position_ids'].tolist() == [[1,1,0,1],[1,0,1,2]]
    tok, table, ids = panel()
    if not q06:
        prompts(tok, table, ids)
    log('panel', len(ids), hashlib.sha256(json.dumps(ids).encode()).hexdigest())
    for step in steps:
        if step == 200 and not require_all and not (src/'batch-64/train/checkpoint-200').exists():
            log('pending', step)
            continue
        load(step, True)
    log('CHECK_OK')


@torch.no_grad()
def generate(rank):
    tok, table, ids = panel()
    model = load(100)
    cfg = GenerationConfig(pad_token_id=tok.pad_token_id, eos_token_id=151643, use_cache=True,
                           max_new_tokens=1024, do_sample=True, temperature=1., top_p=1., top_k=0)
    rows = []
    for j, idx in enumerate(ids[rank::8]):
        x = prompts(tok, table, [idx]*8).to('cuda')
        torch.manual_seed(121900+rank+8*j)
        y = generate_with_cuda_graph(model, model.generate, **x, generation_config=cfg,
                                     use_model_defaults=False)[:, x.input_ids.size(1):].tolist()
        tokens = [a[:a.index(151643)+1] if 151643 in a else a for a in y]
        rewards = custom_accuracy_reward([[dict(role='assistant', content=t)]
                                          for t in tok.batch_decode(tokens, skip_special_tokens=True)],
                                         [table['solution'][idx].as_py()]*8)
        assert len(rewards) == 8 and set(rewards) <= {0,1}
        rows.append(dict(idx=idx, prompt=x.input_ids[0].tolist(), tokens=tokens, rewards=rewards))
        log('generate', rank, j+1, '/8', idx, sum(rewards))
    (out/f'panel-{rank}.json').write_text(json.dumps(rows))


def dense(layer, x):
    w = layer.warmup_linear
    return layer.ulinear(layer.s * (x @ layer.vlinear.weight.T)) + torch.nn.functional.linear(x, w.weight, w.bias)


def bwd16(g, residual, weight, mean, cache, need_x, need_w):
    # Same aligned FP4 forward and clip derivative, BF16 products on pre-QDQ operands.
    return (g @ weight if need_x else None,
            g.T @ (residual + mean) if need_w else None)


def inputs(row):
    p, seq = row['prompt'], row['tokens']
    n = max(map(len, seq))
    ids = torch.tensor([p+t+[151643]*(n-len(t)) for t in seq], device='cuda')
    mask = torch.tensor([[1]*(len(p)+len(t))+[0]*(n-len(t)) for t in seq], device='cuda')
    r = torch.tensor(row['rewards'], dtype=torch.float32, device='cuda')
    return ids, mask, n, (r-r.mean())/(r.std()+1e-4)


@torch.no_grad()
def derivative(z, ids, mask, n, adv):
    dz = torch.empty_like(z)
    live = mask[:, -n:]
    for i, logits in enumerate(z):
        p = logits.float().softmax(-1)
        p.scatter_add_(1, ids[i,-n:,None], -torch.ones_like(p[:,:1]))
        dz[i].copy_(p*(adv[i]*live[i,:,None]/live.sum()))
    return dz


def measure(model, row, mode, fixed, step):
    ids, mask, n, adv = inputs(row)
    torch.manual_seed(4200+row['idx']+int(mode=='fp4_repeat'))
    model.zero_grad(set_to_none=True)
    with patch.object(BitLinear, 'forward', dense if mode=='bf16' else BitLinear.forward), \
         patch.object(ab, 'gradients', bwd16 if mode=='fp4_bwd16' else ab.gradients):
        z = model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=n+1).logits[:,:-1]
        if fixed is None:
            dz = derivative(z, ids, mask, n, adv)
        else:
            dz = fixed.to('cuda')
        z.backward(dz)
        norms = {k:p.grad.detach().norm(dtype=torch.float32) for k,p in model.named_parameters()
                 if p.grad is not None}
        vals = torch.stack(list(norms.values()))
        assert len(norms) == len(list(model.parameters())) and vals.isfinite().all() and vals.norm()>0
        record = dict(step=step, idx=row['idx'], mode=mode, fixed=fixed is not None,
                      norm=float(vals.norm()), params=dict(zip(norms, vals.tolist())))
        return record, dz.cpu() if step==100 and mode=='fp4' and fixed is None else None


def replay(rank):
    rows = [g for g in json.loads((out/f'panel-{rank}.json').read_text()) if 0<sum(g['rewards'])<8]
    refs = {}
    with (out/f'rank-{rank}.jsonl').open('x') as f:
        for step in steps:
            if not rows:
                break
            model = load(step)
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            model.train()
            for i,row in enumerate(rows):
                for mode in modes:
                    for fixed in (False,True):
                        if step==100 and mode=='fp4' and fixed:
                            record = dict(record, fixed=True)
                        else:
                            record, dz = measure(model,row,mode,refs[row['idx']] if fixed else None,step)
                            if dz is not None:
                                refs[row['idx']] = dz
                        print(json.dumps(record,allow_nan=False),file=f,flush=True)
                        log(step,rank,i+1,len(rows),mode,fixed,record['norm'])
            del model
            torch.cuda.empty_cache()


if __name__ == '__main__':
    if sys.argv[1] in ('check','ready'):
        check(sys.argv[1]=='ready')
    else:
        {'generate': generate, 'replay': replay}[sys.argv[1]](int(sys.argv[2]))
