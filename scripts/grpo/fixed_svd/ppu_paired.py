"""Evaluate exported Pro factorial checkpoints on post2 without changing their parameters."""
import json
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from qwen_protocol import STOPS, check_tokens, first_completion
from grpo import custom_accuracy_reward
from Metis.Metis.native_fp4 import condition_fp4_input
from Metis.Metis.quant import Cast2NVFp4e2m1BlockNOSR
from rollout_cuda_graph import generate_with_cuda_graph

qdq = Cast2NVFp4e2m1BlockNOSR.quantize_dequantize


class Projection(torch.nn.Module):
    def __init__(self, state, name, split, calibration):
        super().__init__()

        def take(key, quant=False):
            x = state.pop(name + '.' + key).to(device='cuda', dtype=torch.bfloat16)
            return qdq(x).to(x.dtype) if quant and calibration is not None else x

        self.weight = take('warmup_linear.weight', True)
        self.split = split
        if split:
            self.u = take('ulinear.weight')
            self.v = take('vlinear.weight', True)
            self.s = take('s')
            assert self.s.numel() == 64
        self.calibration = calibration

    def forward(self, x):
        x = x.to(self.weight.dtype)
        if self.calibration is not None:
            mean, peak = self.calibration
            anchored = condition_fp4_input((x - mean).flatten(0, -2), peak)
            x = qdq(anchored)[:-1].reshape_as(x).to(x.dtype) + mean
        y = x @ self.weight.T
        if self.split:
            y = y + (((x @ self.v.T) * self.s) @ self.u.T)
        return y


def load(base, root, arm, step, mode):
    ck = root / arm / 'batch-16-rollout-128/train' / f'checkpoint-{step}'
    assert json.loads((ck / 'trainer_state.json').read_text())['global_step'] == step
    state = load_file(str(ck / 'model.safetensors'))
    model = AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation='sdpa')
    centered = arm in 'BD'
    profile = torch.load(root / ('kall.pt' if centered else 'k0.pt'), map_location='cpu', weights_only=True)
    used = set()
    count = 0
    for name, layer in list(model.named_modules()):
        if not name.endswith('_proj') or not isinstance(layer, torch.nn.Linear):
            continue
        key = name.replace('.k_proj', '.q_proj').replace('.v_proj', '.q_proj').replace('.up_proj', '.gate_proj')
        mean, raw, residual = profile[key]
        peak = residual if centered else raw
        assert peak.numel() == 1 and peak.item() > 0 and mean.shape == (layer.in_features,)
        if not centered:
            assert mean.count_nonzero() == 0
        calibration = None
        if mode in ('qdq', 'native', 'rounded', 'code'):
            calibration = (mean.bfloat16().cuda(), peak.reshape(()).bfloat16().cuda())
        parent, attr = name.rsplit('.', 1)
        setattr(model.get_submodule(parent), attr, Projection(state, name, arm in 'CD', calibration))
        used.add(key)
        count += 1
    assert count == 196 and used == set(profile) and len(used) == 112
    if 'lm_head.weight' not in state and model.config.tie_word_embeddings:
        state['lm_head.weight'] = state['model.embed_tokens.weight']
    model.load_state_dict(state, strict=True)
    return model.cuda().eval()


def loop_start(tokens):
    # First run of four identical blocks spanning at least 64 tokens.
    for end in range(64, len(tokens) + 1):
        for width in range(16, min(64, end // 4) + 1):
            if tokens[end - 1] == tokens[end - width - 1] and (
                    tokens[end - 4 * width:end] == tokens[end - width:end] * 4):
                return end - 4 * width
    return None


@torch.no_grad()
def main(root, base, arm, step, mode, batch, *, start_question=0, stop_question=128, default_thinking=False):
    start = time.monotonic()
    dest = root / 'paired' / f'{step}-{arm}-{mode}.jsonl'
    assert 0 <= start_question < stop_question <= 128
    assert start_question % batch == stop_question % batch == 0
    if (start_question, stop_question) != (0, 128):
        dest = dest.with_name(f'{dest.stem}-{start_question:03d}-{stop_question:03d}.jsonl')
    if dest.is_file():
        assert len(dest.read_text().splitlines()) == (stop_question-start_question)*8
        return
    tok = AutoTokenizer.from_pretrained(base, padding_side='left', local_files_only=True)
    panel = json.loads((root / 'manifest.json').read_text())['panel'][:128]
    assert len(set(panel)) == 128 and batch in (8, 16)
    data = pq.read_table(root / 'data/train-00003-of-00010.parquet', columns=['prompt', 'solution'])
    model = load(base, root, arm, step, mode)
    check_tokens(tok)
    cfg = GenerationConfig(pad_token_id=tok.pad_token_id, eos_token_id=list(STOPS),
                           max_new_tokens=1024, do_sample=True, temperature=1., top_p=1., top_k=0, use_cache=True)
    template_kwargs = {} if default_thinking else {"enable_thinking": False}
    tmp = dest.with_suffix('.partial')
    with tmp.open('w') as out:
        for offset in range(start_question, stop_question, batch):
            ids = [i for i in panel[offset:offset + batch] for _ in range(8)]
            inputs = tok.apply_chat_template([data['prompt'][i].as_py() for i in ids], tokenize=True,
                                             return_dict=True, return_tensors='pt', padding=True,
                                             add_generation_prompt=True, **template_kwargs).to('cuda')
            if default_thinking:
                suffix = tok.encode('<|im_start|>assistant\n', add_special_tokens=False)
                assert all(row == suffix for row in inputs.input_ids[:, -len(suffix):].tolist())
            prepared = model.prepare_inputs_for_generation(
                inputs.input_ids, attention_mask=inputs.attention_mask,
                cache_position=torch.arange(inputs.input_ids.size(1), device='cuda'))
            mask = inputs.attention_mask.bool()
            assert torch.equal(prepared['position_ids'][mask], (inputs.attention_mask.cumsum(-1) - 1)[mask])
            torch.manual_seed(42 + offset)
            outputs = generate_with_cuda_graph(model, model.generate, **inputs, generation_config=cfg,
                                               use_model_defaults=False)
            tokens = outputs[:, inputs.input_ids.shape[1]:].tolist()
            rows = [first_completion(t) for t in tokens]
            texts = tok.batch_decode(rows, skip_special_tokens=True)
            solutions = [data['solution'][i].as_py() for i in ids]

            def reward(ss, gold):
                return custom_accuracy_reward([[{'role': 'assistant', 'content': s}] for s in ss], gold)

            rewards = reward(texts, solutions)
            assert set(rewards) <= {0, 1}
            for i, (t, r) in enumerate(zip(rows, rewards, strict=True)):
                group = rewards[i // 8 * 8:i // 8 * 8 + 8]
                loop = loop_start(t)
                before = None if loop is None else reward([tok.decode(t[:loop], skip_special_tokens=True)],
                                                           [solutions[i]])[0]
                stopped = t[-1] in STOPS
                assert stopped or len(t) == 1024
                out.write(json.dumps(dict(prompt_id=ids[i], generation=i % 8, reward=r, group_hits=sum(group),
                                          terminated=stopped, stop_id=t[-1] if stopped else None, length=len(t), loop_start=loop, prefix_reward=before,
                                          batch_questions=batch, token_ids=t)) + '\n')
            out.flush()
            done = offset + batch - start_question
            total = stop_question - start_question
            elapsed = time.monotonic() - start
            print(time.strftime('%FT%T'), dest.name, f'{done}/{total} elapsed={elapsed:.1f}s '
                  f'eta={elapsed*(total-done)/done:.1f}s', flush=True)
    tmp.replace(dest)


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], int(sys.argv[6]))
