"""Evaluate retained steps with the original matched 128-question panel, two GPUs per arm."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def evaluate(root, recipe, manifest, step):
    import torch
    from transformers import GenerationConfig

    from eval_native_fixed_grpo import BitLinear, custom_accuracy_reward, generate_with_cuda_graph, load_eval_model
    from fixed_svd import install
    from qwen06_step0_panel import MODEL, phase, table, tokenize

    torch.manual_seed(42)
    ck = root/recipe/'batch-32-rollout-128/train'/f'checkpoint-{step}'
    assert json.loads((ck/'trainer_state.json').read_text())['global_step'] == step
    dest = root/recipe/f'heldout-{step}.jsonl'
    if dest.exists():
        assert len(dest.read_text().splitlines()) == 1024
        return
    panel = json.loads(manifest.read_text())
    assert len(set(panel)) == len(panel) == 128
    data = table(3)
    model, tok = load_eval_model(MODEL, ck, 'moving_mean_64_w_svd', None)
    install(model, BitLinear, recipe, root/'profile.pt')
    cfg = GenerationConfig(pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                           max_new_tokens=1024, do_sample=True, temperature=1., top_p=1., top_k=0, use_cache=True)
    begin = time.monotonic()
    tmp = dest.with_suffix('.partial')
    with torch.no_grad(), tmp.open('w') as out:
        for offset in range(0, 128, 16):
            ids = [i for i in panel[offset:offset+16] for _ in range(8)]
            inputs = tokenize(tok, data, ids)
            outputs = generate_with_cuda_graph(model, model.generate, set_mean_phase=phase, **inputs,
                                              generation_config=cfg, use_model_defaults=False)
            tokens = outputs[:, inputs.input_ids.shape[1]:]
            eos = tokens.eq(tok.eos_token_id)
            valid = eos.cumsum(1).eq(eos.long())
            rows = [t[m].tolist() for t,m in zip(tokens,valid,strict=True)]
            texts = tok.batch_decode(rows, skip_special_tokens=True)
            rewards = custom_accuracy_reward([[{'role':'assistant','content':s}] for s in texts],
                                             [data['solution'][q].as_py() for q in ids])
            assert set(rewards) <= {0,1}
            for i, (t,r) in enumerate(zip(rows,rewards,strict=True)):
                assert t[-1] == tok.eos_token_id or len(t) == 1024
                out.write(json.dumps(dict(prompt_id=ids[i],generation=i%8,reward=r,length=len(t),
                                          terminated=t[-1] == tok.eos_token_id,token_ids=t))+'\n')
            out.flush()
            done = offset+16
            elapsed = time.monotonic()-begin
            print(time.strftime('%FT%T'), recipe, step, f'{done}/128 elapsed={elapsed:.1f}s '
                  f'eta={elapsed*(128-done)/done:.1f}s', flush=True)
    tmp.replace(dest)


if __name__ == '__main__':
    root, recipe, path = sys.argv[1:4]
    if len(sys.argv) == 5:
        evaluate(Path(root), recipe, Path(path), int(sys.argv[4]))
    else:
        gpus = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
        for pair in ((400,450), (200,300)):
            procs = [subprocess.Popen([sys.executable, '-u', __file__, root, recipe, path, str(step)],
                                     env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu))
                     for gpu, step in zip(gpus, pair, strict=True)]
            if any([p.wait() for p in procs]):
                raise SystemExit(1)
        print(time.strftime('%FT%T'), recipe, 'evaluation complete')
