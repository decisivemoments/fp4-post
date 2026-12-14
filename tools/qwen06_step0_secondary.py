"""One non-thinking sample per held-out question and KL on shared BF16 thinking prefixes."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from qwen06_step0_panel import (MODEL, configure, custom_accuracy_reward, generate,
                                load_eval_model, positions, table)


@torch.no_grad()
def common_kl(model, teacher, batch):
    # Same 32 questions, first BF16 response per question. All paths use mask-relative positions.
    def get(key):
        return torch.tensor(batch[key][::8], device='cuda')

    ids = torch.cat((get('prompt'), get('tokens')), 1)
    m = torch.cat((get('prompt_mask'), get('valid')), 1)
    keep = get('valid')[:, ::64]
    idx = torch.arange(0, 1024, 64, device='cuda') + batch['prompt'].shape[1] - 1
    def predict(net):
        logits = net(input_ids=ids, attention_mask=m, position_ids=positions(m), use_cache=False,
                     logits_to_keep=idx).logits
        return logits.float().log_softmax(-1)
    ref, other = predict(teacher), predict(model)
    kl = (ref.exp() * (ref-other)).sum(-1)
    assert torch.isfinite(kl).all()
    return (kl*keep).sum(1).cpu().numpy(), keep.sum(1).cpu().numpy()


@torch.no_grad()
def main(root, label):
    start = time.monotonic()
    torch.manual_seed(42)
    recipe = {'A':'bf16', 'B':'direct'}.get(label, 'moving_mean_64_w_svd')
    model, tok = load_eval_model(MODEL, None, recipe, None)
    teacher, _ = load_eval_model(MODEL, None, 'bf16', None)
    configure(model, label, root)
    panel = json.loads((root/'manifest.json').read_text())['panel']
    data = table(3)
    prompts = [data['prompt'][i].as_py() for i in panel]
    inputs = tok.apply_chat_template(prompts, tokenize=True, return_dict=True, return_tensors='pt',
                                     padding=True, add_generation_prompt=True, enable_thinking=False).to('cuda')
    assert tok.decode(inputs.input_ids[0]).endswith('<think>\n\n</think>\n\n')
    output, ids, valid, eos = generate(model, tok, inputs, 1024, 42)
    texts = tok.batch_decode([t[m].tolist() for t,m in zip(ids, valid)], skip_special_tokens=True)
    rewards = custom_accuracy_reward([[{'role':'assistant','content':s}] for s in texts],
                                     [data['solution'][q].as_py() for q in panel])
    assert set(rewards) <= {0,1}
    print(time.strftime('%FT%T'), label, 'non-thinking correct', sum(rewards), 'capped', (~eos).sum().item(),
          'elapsed_s', round(time.monotonic()-start), flush=True)
    totals, counts = [], []
    for offset in range(0,256,32):
        with np.load(root / f'A-{offset:03}.npz') as batch:
            assert np.array_equal(batch['questions'][::8], panel[offset:offset+32])
            t, n = common_kl(model, teacher, batch)
            totals.extend(t)
            counts.extend(n)
    np.savez(root/f'extra-{label}.npz', questions=panel, rewards=rewards, capped=(~eos).cpu().numpy(),
             lengths=valid.sum(1).cpu().numpy(), tokens=ids.cpu().numpy(), prompt=inputs.input_ids.cpu().numpy(),
             kl_sum=totals, kl_count=counts)
    print(time.strftime('%FT%T'), label, 'shared KL', sum(totals)/sum(counts), 'elapsed_s',
          round(time.monotonic()-start), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2])
