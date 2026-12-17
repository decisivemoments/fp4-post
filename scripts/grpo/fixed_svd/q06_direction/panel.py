"""Fixed G8 trajectories from Qwen3-0.6B step 100."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from grpo import MetisArgs, replace_model_with_metis, install_fixed_qdq_svd, custom_accuracy_reward

from q06_positions import align_positions
from rollout_cuda_graph import generate_with_cuda_graph

root = Path(os.environ['PROBE_ROOT'])
source = root.parent / os.environ['ARM']
base = Path(os.environ['PROBE_BASE'])
sha = 'e7f9c62aa6bc606d858766fd9fefbe42da2d07c5379bb0847843cfbbb8232f1f'


def checkpoint(step):
    ck = source / f'batch-64/train/checkpoint-{step}'
    assert json.loads((ck/'trainer_state.json').read_text())['global_step'] == step
    assert hashlib.sha256((source/'kall.pt').read_bytes()).hexdigest() == sha
    return ck


def load(step):
    ck = checkpoint(step)
    torch.manual_seed(42)
    model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, torch_dtype=torch.bfloat16,
                                                attn_implementation='sdpa')
    args = MetisArgs(enable_forward_svd=True, forward_svd_rank=64, enable_activation_svd=False,
                     enable_backward_svd=False, cache_quantized_weight=True)
    model = replace_model_with_metis(model, args).to(device='cuda', dtype=torch.bfloat16)
    state = load_file(str(ck/'model.safetensors'))
    model.load_state_dict(state, strict=True)
    del state
    install_fixed_qdq_svd(model, source/'kall.pt')
    model.register_forward_pre_hook(align_positions, with_kwargs=True)
    print(time.strftime('%FT%T'), 'LOADED', step, flush=True)
    return model.eval()


@torch.no_grad()
def generate(rank):
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side='left')
    data = pq.read_table(root.parent/'train-data/train.parquet', columns=['prompt','solution'])
    exclude = set(json.loads((source/'manifest.json').read_text())['calibration'])
    panel = random.Random(1216).sample([i for i in range(len(data)) if i not in exclude], 64)
    ids = [i for i in panel[rank*8:rank*8+8] for _ in range(8)]
    x = tok.apply_chat_template([data['prompt'][i].as_py() for i in ids], tokenize=True,
                                enable_thinking=source.name=='post3', add_generation_prompt=True, padding=True,
                                return_tensors='pt', return_dict=True).to('cuda')
    if source.name == "test":
        assert all(s.endswith('<think>\n\n</think>\n\n') for s in tok.batch_decode(x.input_ids))
    from replay import BitLinear, split_for_restore
    BitLinear.split = split_for_restore
    model = load(100)
    cfg = GenerationConfig(pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, use_cache=True,
                           max_new_tokens=1024, do_sample=True, temperature=1., top_p=1., top_k=0)
    torch.manual_seed(20261216 + rank)
    output = generate_with_cuda_graph(model, model.generate, **x, generation_config=cfg, use_model_defaults=False)
    answer = output[:, x.input_ids.size(1):].tolist()
    tokens = [a[:a.index(tok.eos_token_id)+1] if tok.eos_token_id in a else a for a in answer]
    text = tok.batch_decode(tokens, skip_special_tokens=True)
    rewards = custom_accuracy_reward([[dict(role='assistant',content=s)] for s in text],
                                     [data['solution'][i].as_py() for i in ids])
    assert set(rewards) <= {0,1}
    prompts = [row[m.bool()].tolist() for row,m in zip(x.input_ids,x.attention_mask)]
    rows = [dict(idx=i, prompt=p, tokens=t, reward=r) for i,p,t,r in zip(ids,prompts,tokens,rewards)]
    path = root/f'panel-{rank}.json'
    path.with_suffix('.tmp').write_text(json.dumps(rows))
    path.with_suffix('.tmp').replace(path)
    print(time.strftime('%FT%T'), 'PANEL_OK',rank,sum(rewards),[sum(rewards[i:i+8]) for i in range(0,64,8)])


if __name__ == '__main__':
    generate(int(sys.argv[1]))
