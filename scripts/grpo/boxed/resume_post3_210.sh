#!/bin/bash
set -eo pipefail
w=$1
r=$w/fp4-post/outputs/grpo/ppu-math7-base-1218
d=$PWD
[[ -n $TMUX && $(hostname) == post3--* && ! -e code ]]
trap 'rc=$?; echo "$(date -Is) exit $rc"' EXIT
echo "$(date -Is) $(hostname)"
ppu-smi | grep 'No running processes found'
(cd "$r"; sha256sum -c inputs.sha256 >"$d/verified.log")
cp -r "$r/code" .
code=$d/code
cd "$w"
source runtime/activate-fp4-ppu.sh
cd "$d"
export PYTHON_EXEC=$w/runtime/envs/fp4-ppu/bin/python
export PATH="$(dirname "$PYTHON_EXEC"):$PATH" PYTHONPATH="$code/src:$code/src/grpo:$code:$code/tools:$r/../ppu-qad-qwen3-0p6-2026-12-11/dependencies/tb-python:/tmp/fp4-qad-20261211-deps:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false NCCL_DEBUG=WARN
export TRITON_CACHE_DIR=$(mktemp -d /tmp/aligned.XXXXXXXX)
"$PYTHON_EXEC" - "$r" <<'PY'
import json,sys,shlex,os,hashlib
from pathlib import Path
from guard_grpo_checkpoints import signature
r=Path(sys.argv[1])
d=Path.cwd()
ck=r/'batch-64/train/checkpoint-210'
assert signature(ck,210,8)
assert hashlib.sha256((ck/'scheduler.pt').read_bytes()).hexdigest()=='dc5a9b8c72a3628f0b98bf024972a463b51f913b49d5460517a9e202363de907'
dest=ck
s=json.loads((ck/'trainer_state.json').read_text())
assert (s['global_step'],s['train_batch_size'],s['max_steps'])==(210,8,1569)
args=shlex.split((r/'command.sh').read_text().replace(str(r/'code')+'/',str(d/'code')+'/'))
for name,old,new in [('output_dir',r/'batch-64/train',d/'train')]:
    i=args.index('--'+name)+1
    assert args[i]==str(old)
    args[i]=str(new)
args+=['--resume_from_checkpoint',str(dest)]
Path('command.sh').write_text(shlex.join(args)+'\n')
p=d/'code/src/grpo/grpo.py'
src=p.read_text()
key='    trainer.train(resume_from_checkpoint=resume_checkpoint)'
assert src.count(key)==1
# DS owns the optimizer. Restore the exact inspected scalar LambdaLR state without pickle.
patch="""
    def restore210(checkpoint):
        assert trainer.is_deepspeed_enabled and str(checkpoint)==str(resume_checkpoint)
        engine=trainer.model_wrapped
        assert engine.global_steps==210 and engine.train_micro_batch_size_per_gpu()==8
        assert engine.train_batch_size()==512 and trainer._train_batch_size==8
        lr=8.661567877629063e-07
        rates=[g['lr'] for g in engine.optimizer.param_groups]
        assert len(rates)==2 and all(abs(x-lr)<1e-15 for x in rates),rates
        trainer.lr_scheduler.load_state_dict(dict(base_lrs=[1e-6]*2,last_epoch=210,
            verbose=False,_step_count=211,_get_lr_called_within_step=False,
            _last_lr=[lr]*2,lr_lambdas=[{},{}]))
        print('RESUME210',engine.global_steps,engine.train_batch_size(),rates,flush=True)
    trainer._load_optimizer_and_scheduler=restore210
"""
p.write_text(src.replace(key,patch+key))
b=d/'code/src/Metis/Metis/bitlinear.py'
src=b.read_text()
key='                anchored = condition_fp4_input(residual.flatten(0, -2), self.qdq_peak)'
assert src.count(key)==1
patch="""                if residual.numel() > 33554432:
                    flat = residual.flatten(0, -2)
                    out = torch.empty_like(flat)
                    for begin in range(0, flat.size(0), 1024):
                        part = flat[begin:begin+1024]
                        chunk = condition_fp4_input(part, self.qdq_peak)
                        out[begin:begin+1024].copy_(operand(chunk, False)[0][:-1])
                    return out.view_as(residual)
"""
b.write_text(src.replace(key,patch+key))
PY
CUDA_VISIBLE_DEVICES=0 "$PYTHON_EXEC" -u - <<'PY'
import torch, types
from Metis.Metis.bitlinear import BitLinear,condition_fp4_input,operand
torch.manual_seed(210)
for width in (3584,18944):
    rows=33554432//width+17
    x=torch.randn(rows,width,device='cuda',dtype=torch.bfloat16)
    peak=x.new_tensor(2.)
    layer=types.SimpleNamespace(qdq_peak=peak,qdq_center=x.new_zeros(width),compute_dtype=x.dtype,aligned_forward=True)
    torch.cuda.reset_peak_memory_stats()
    y=BitLinear._quantize_shared_activation(layer,x,None,None)
    chunked=torch.cuda.max_memory_allocated()
    del y
    torch.cuda.reset_peak_memory_stats()
    ref=operand(condition_fp4_input(x,peak),False)[0][:-1]
    full=torch.cuda.max_memory_allocated()
    assert torch.equal(ref,BitLinear._quantize_shared_activation(layer,x,None,None))
    print('EQUAL',rows,width,'peak bytes full/chunked',full,chunked)
PY
unset MATH7_BATCH_PROBE
mkdir train
sha256sum command.sh code/src/grpo/grpo.py code/src/Metis/Metis/bitlinear.py >resume.sha256
ppu-smi | grep 'No running processes found'
"$PYTHON_EXEC" -u "$code/tools/guard_grpo_checkpoints.py" "$d/train" --ranks 8 --final-step 1569 --interval 10 >guard.log 2>&1 &
guard=$!
cd "$w/fp4-post"
if bash "$d/command.sh" >"$d/run.log" 2>&1; then wait "$guard"; else kill "$guard" || true; exit 1; fi

