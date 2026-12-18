"""Build one BF16 non-thinking profile from 256 training prompts, before GRPO."""
import json
import random
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from rollout_cuda_graph import generate_with_cuda_graph


def prompts(root, base):
    from boxed_guard import validate
    validate(root.parent/'train-data')
    data = pq.read_table(root.parent/'train-data/train.parquet', columns=['prompt'])
    ids = random.Random(42).sample(range(len(data)), 256)
    if not (root/'manifest.json').exists():
        (root/'manifest.json').write_text(json.dumps(dict(calibration=ids, enable_thinking=False)))
    assert ids == json.loads((root/'manifest.json').read_text())['calibration']
    assert len(ids) == len(set(ids)) == 256
    tok = AutoTokenizer.from_pretrained(base, padding_side='left', local_files_only=True)
    inputs = tok.apply_chat_template([data['prompt'][i].as_py() for i in ids], enable_thinking=False,
                                     tokenize=True, return_dict=True, return_tensors='pt',
                                     padding=True, add_generation_prompt=True)
    if json.loads((Path(base)/'config.json').read_text())['model_type'] == 'qwen2':
        assert tok.eos_token_id == 151643
        suffix = '<|im_start|>assistant\n'
    else:
        suffix = '<think>\n\n</think>\n\n'
    assert all(s.endswith(suffix) for s in tok.batch_decode(inputs.input_ids))
    print('Nonthinking prompts OK', inputs.input_ids.shape, flush=True)
    return tok, inputs


@torch.no_grad()
def collect(root, base, rank):
    tok, inputs = prompts(root, base)
    if rank < 0:
        return
    start = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, torch_dtype=torch.bfloat16,
                                                attn_implementation='sdpa').cuda().eval()
    config = GenerationConfig(pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, use_cache=True,
                              max_new_tokens=1024, do_sample=True, temperature=1., top_p=1., top_k=0)
    sl = slice(32*rank, 32*(rank+1))
    ids, mask = inputs.input_ids[sl].cuda(), inputs.attention_mask[sl].cuda()
    torch.manual_seed(142+rank)
    output = generate_with_cuda_graph(model, model.generate, input_ids=ids, attention_mask=mask,
                                      generation_config=config, use_model_defaults=False)
    eos = output[:, ids.size(1):].eq(tok.eos_token_id)
    mask = torch.cat([mask, (eos.long().cumsum(-1) - eos.long()).eq(0).long()], dim=1)
    torch.save((output.cpu(), mask.cpu()), root / f'panel-{rank}.pt')
    print(time.strftime('%FT%T'), 'generated 32', time.monotonic()-start, flush=True)
    stats = {}

    def hook(layer, args):
        x = args[0][live]
        key = layer.profile_key
        total = x.sum(0, dtype=torch.float32)
        lo, hi = x.aminmax(dim=0)
        if key in stats:
            prev, low, high = stats[key]
            total += prev
            lo, hi = torch.minimum(lo, low), torch.maximum(hi, high)
        stats[key] = total, lo, hi

    for name, layer in model.named_modules():
        if name.endswith(('.q_proj', '.o_proj', '.gate_proj', '.down_proj')):
            layer.profile_key = name
            layer.register_forward_pre_hook(hook)
    for i in range(0, 32, 8):
        m = mask[i:i+8]
        live = m.bool()
        model(input_ids=output[i:i+8], attention_mask=m,
              position_ids=(m.cumsum(-1)-1).masked_fill(~live, 1), logits_to_keep=1, use_cache=False)
    assert len(stats) == 112
    torch.save((int(mask.sum()), stats), root / f'profile-{rank}.pt')
    print(time.strftime('%FT%T'), 'profile saved', rank, time.monotonic()-start, flush=True)


def combine(root):
    parts = [torch.load(root/f'profile-{i}.pt', map_location='cpu', weights_only=True) for i in range(8)]
    count = sum(n for n, _ in parts)
    profile = {}
    for key in parts[0][1]:
        total, low, high = [torch.stack(tensors) for tensors in zip(*(p[key] for _, p in parts))]
        mean = (total.sum(0)/count).bfloat16()
        lo, hi = low.amin(0), high.amax(0)
        raw = torch.maximum(lo.abs(), hi.abs()).max()
        centered = torch.maximum((lo-mean).abs(), (hi-mean).abs()).max()
        assert torch.isfinite(mean).all() and 0 < centered < float('inf') and 0 < raw < float('inf')
        profile[key] = mean, raw, centered
    assert len(profile) == 112
    torch.save(profile, root/'kall.pt.tmp')
    (root/'kall.pt.tmp').replace(root/'kall.pt')
    print('groups', len(profile), 'valid tokens', count)


if __name__ == '__main__':
    root, base, task = sys.argv[1:]
    if task == 'merge':
        combine(Path(root))
    else:
        collect(Path(root), base, int(task))
