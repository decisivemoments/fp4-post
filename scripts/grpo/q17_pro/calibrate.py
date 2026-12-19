"""Recompute the factorial panel with Qwen3-1.7B, non-thinking template."""
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from rollout_cuda_graph import generate_with_cuda_graph


@torch.no_grad()
def calibrate(root, base):
    data = pq.read_table('outputs/grpo/native-fixed-mean16-2026-12-06/initial/train/train-00001-of-00010.parquet',
                         columns=['prompt'])
    ids = json.loads((root/'manifest.json').read_text())['calibration']
    assert ids == random.Random(42).sample(range(len(data)), 256)
    tok = AutoTokenizer.from_pretrained(base, padding_side='left', local_files_only=True)
    inputs = tok.apply_chat_template([data['prompt'][i].as_py() for i in ids], tokenize=True,
                                     return_dict=True, return_tensors='pt', padding=True,
                                     enable_thinking=False, add_generation_prompt=True).to('cuda')
    assert all(s.endswith("<think>\n\n</think>\n\n") for s in tok.batch_decode(inputs.input_ids))
    print("NONTHINKING_OK", len(ids), flush=True)
    print('panel', inputs.input_ids.shape, flush=True)
    model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, torch_dtype=torch.bfloat16,
                                                attn_implementation='sdpa').cuda().eval()
    cfg = GenerationConfig(pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                           max_new_tokens=1024, do_sample=True, temperature=1., top_p=1., top_k=0, use_cache=True)
    torch.manual_seed(142)
    out = generate_with_cuda_graph(model, model.generate, **inputs, generation_config=cfg, use_model_defaults=False)
    eos = out[:, inputs.input_ids.size(1):].eq(tok.eos_token_id)
    mask = torch.cat((inputs.attention_mask, eos.cumsum(1).eq(eos.long())), 1)
    torch.save((out.cpu(), mask.cpu()), root/'calibration.pt')
    print('generated', int(mask.sum()), flush=True)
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

    for name, layer in model.named_modules():
        if name.endswith(('.q_proj', '.o_proj', '.gate_proj', '.down_proj')):
            layer.key = name
            layer.register_forward_pre_hook(collect)
    for i in range(0, len(ids), 16):
        m = mask[i:i+16]
        live = m.bool()
        model(input_ids=out[i:i+16], attention_mask=m, position_ids=(m.cumsum(1)-1).masked_fill(~live, 1), use_cache=False, logits_to_keep=1)
    assert len(stats) == 112
    profile = {}
    for name, (total, lo, hi) in stats.items():
        mean = (total/mask.sum()).bfloat16()
        raw = torch.maximum(hi.abs(), lo.abs()).max()
        centered = torch.maximum((hi-mean).abs(), (lo-mean).abs()).max()
        assert torch.isfinite(mean).all() and 0 < centered < float('inf') and 0 < raw < float('inf')
        profile[name] = mean.cpu(), raw.cpu(), centered.cpu()
    torch.save(profile, root/'kall.tmp')
    (root/'kall.tmp').replace(root/'kall.pt')
    print('groups', len(profile), flush=True)


if __name__ == '__main__':
    calibrate(Path(sys.argv[1]), sys.argv[2])
