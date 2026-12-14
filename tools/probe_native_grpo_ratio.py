"""Measure actual behavior vs TRL token probabilities on the Qwen 0.6B held-out panel."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import GenerationConfig
from trl.trainer.utils import selective_log_softmax

from eval_native_fixed_grpo import BitLinear, custom_accuracy_reward, generate_with_cuda_graph, load_eval_model
from same_weight_logprobs import _TokenLogprobs


def phase(value):
    BitLinear.rollout_mean_phase = value


@torch.enable_grad()
def score(model, ids, mask, width, aligned):
    positions = mask.cumsum(-1).sub(1).masked_fill(mask.eq(0), 1) if aligned else None
    logits = model(input_ids=ids, attention_mask=mask, position_ids=positions,
                   use_cache=False, logits_to_keep=width + 1).logits[:, :-1]
    return selective_log_softmax(logits / 1.0, ids[:, -width:]).detach().float()


@torch.no_grad()
def main():
    root, checkpoint, model_dir, shard = map(Path, sys.argv[1:5])
    torch.manual_seed(42)
    panel = json.loads((root / 'prompt-manifest.json').read_text())
    data = pq.read_table(shard, columns=['prompt', 'solution'])
    model, tokenizer = load_eval_model(model_dir, checkpoint, 'moving_mean_64_w_svd', None)
    model.gradient_checkpointing_enable()
    if len(sys.argv) == 6:
        # Fresh samples from the first 16 prompts. Calibrate on the disjoint second batch.
        from probe_ratio_controls import calibrate, install, read_batch

        previous = read_batch(Path(sys.argv[5]) / f'{checkpoint.name}-016.npz')
        panel = panel[:16]
        assert set(panel).isdisjoint(previous['questions'].tolist())
        install(model, calibrate(model, previous), 'mean_amax')
    cfg = GenerationConfig(pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                           max_new_tokens=1024, do_sample=True, temperature=1., top_p=1., top_k=0, use_cache=True)
    start = time.monotonic()
    for offset in range(0, len(panel), 16):
        questions = np.repeat(panel[offset:offset+16], 8).tolist()
        prompts = [data['prompt'][i].as_py() for i in questions]
        solutions = [data['solution'][i].as_py() for i in questions]
        inputs = tokenizer.apply_chat_template(prompts, tokenize=True, return_dict=True, return_tensors='pt',
                                               padding=True, add_generation_prompt=True).to('cuda')
        tap = _TokenLogprobs(len(questions))
        model.eval()
        output = generate_with_cuda_graph(model, model.generate, set_mean_phase=phase, **inputs,
                                          generation_config=cfg, use_model_defaults=False, logits_processor=[tap])
        tap.finish(output)
        rollout = torch.stack(tap.chosen, dim=1)
        tokens = output[:, inputs.input_ids.shape[1]:]
        assert tokens.shape == rollout.shape and BitLinear.rollout_mean_phase is None
        eos = tokens.eq(cfg.eos_token_id)
        valid = eos.cumsum(1).eq(eos.long())
        texts = tokenizer.batch_decode([t[m].tolist() for t, m in zip(tokens, valid)], skip_special_tokens=True)
        rewards = custom_accuracy_reward([[{'role': 'assistant', 'content': t}] for t in texts], solutions)
        assert set(rewards) <= {0, 1}
        mask = torch.cat([inputs.attention_mask, valid], 1)
        order = torch.randperm(len(tokens), generator=torch.Generator().manual_seed(42 + offset)).cuda()
        results = dict(rollout=rollout, valid=valid, tokens=tokens, terminated=eos.any(1),
                       order=order, prompt=inputs.input_ids, prompt_mask=inputs.attention_mask)
        model.train()
        for key in ('train', 'aligned'):
            result = torch.empty_like(rollout)
            for rows in order.split(32):
                result[rows] = score(model, output[rows], mask[rows], tokens.shape[1], key == 'aligned')
            assert torch.isfinite(result[valid]).all() and torch.isfinite(rollout[valid]).all()
            results[key] = result
        np.savez(root / f'{checkpoint.name}-{offset:03}.npz', questions=questions, rewards=rewards,
                 **{k: v.cpu().numpy() for k, v in results.items()})
        done = offset + 16
        elapsed = time.monotonic() - start
        print(time.strftime('%FT%T'), f'{done}/{len(panel)} elapsed={elapsed:.1f}s '
              f'eta={elapsed*(len(panel)-done)/done:.1f}s', flush=True)


if __name__ == '__main__':
    main()
