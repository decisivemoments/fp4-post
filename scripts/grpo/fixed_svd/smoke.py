"""Check real checkpoint forward, both quantized gradients, BF16 low-rank gradients and positions."""
import sys
from pathlib import Path

import torch

from eval_native_fixed_grpo import BitLinear, load_eval_model
from fixed_svd import install
from probe_native_grpo_ratio import phase
from qwen06_step0_panel import MODEL, generate, table, tokenize, positions
from same_weight_logprobs import _TokenLogprobs


root, ck, recipe = sys.argv[1:]
torch.manual_seed(42)
model, tokenizer = load_eval_model(MODEL, Path(ck), 'moving_mean_64_w_svd', None)
install(model, BitLinear, recipe, Path(root)/'profile.pt')
inputs = tokenize(tokenizer, table(1), [10, 23, 56, 78])
tap = _TokenLogprobs(4)
with torch.no_grad():
    out, tokens, valid, _ = generate(model, tokenizer, inputs, 32, 42, tap)
    tap.finish(out)
    rollout = torch.stack(tap.chosen, dim=1)
    mask = torch.cat((inputs.attention_mask, valid), 1)
model.train()
model.gradient_checkpointing_enable()
observed = []
def record(module, args, kw):
    observed.append(torch.equal(kw['position_ids'], positions(mask)))
hook = model.register_forward_pre_hook(record, with_kwargs=True)
logits = model(input_ids=out, attention_mask=mask, use_cache=False, logits_to_keep=33).logits[:, :-1]
hook.remove()
assert observed == [True]
logp = logits.float().log_softmax(-1).gather(-1, tokens[..., None]).squeeze(-1)
mae = (logp.detach()-rollout)[valid].abs().mean().item()
assert mae < .05, mae
(-logp[valid].mean()).backward()
for key in ('vlinear.weight', 'warmup_linear.weight', 'ulinear.weight', '.s'):
    grads = [p.grad for name, p in model.named_parameters() if name.endswith(key)]
    assert len(grads) == 196 and all(g is not None for g in grads)
    norms = torch.stack([g.float().norm() for g in grads])
    assert torch.isfinite(norms).all() and norms.min() > 0
    print(recipe, key, len(grads), norms.min().item(), norms.max().item())
print('PASS', recipe, 'aligned_mae', mae)
