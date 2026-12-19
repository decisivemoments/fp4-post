#!/bin/bash
set -eo pipefail
w=$1
r=$w/fp4-post/outputs/grpo/ppu-q06-aligned-post2-1217-1
d=$PWD
[[ -n $TMUX && $(hostname) == post2--* && ! -e code ]]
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
ck=r/'batch-64/train/checkpoint-950'
assert signature(ck,950,8)
assert hashlib.sha256((ck/'scheduler.pt').read_bytes()).hexdigest()=='dd9960830a13f17fcc3d63123a7f248a95ef1433c561fb6b464c084ed5168a67'
dest=d/'checkpoint-950'
dest.mkdir()
for p in ck.iterdir():
    if p.name!='trainer_state.json':
        (dest/p.name).symlink_to(p)
s=json.loads((ck/'trainer_state.json').read_text())
assert (s['global_step'],s['train_batch_size'],s['max_steps'])==(950,64,1569)
s['train_batch_size']=32
(dest/'trainer_state.json').write_text(json.dumps(s))
args=shlex.split((r/'command.sh').read_text().replace(str(r/'code')+'/',str(d/'code')+'/'))
for name,old,new in [('output_dir',r/'batch-64/train',d/'train'),('per_device_train_batch_size',64,32),('gradient_accumulation_steps',1,2),('steps_per_generation',1,2)]:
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
    def restore950(checkpoint):
        assert trainer.is_deepspeed_enabled and str(checkpoint)==str(resume_checkpoint)
        engine=trainer.model_wrapped
        assert engine.global_steps==950 and engine.train_micro_batch_size_per_gpu()==32
        assert engine.train_batch_size()==512 and trainer._train_batch_size==32
        lr=3.9451880178457613e-07
        rates=[g['lr'] for g in engine.optimizer.param_groups]
        assert len(rates)==2 and all(abs(x-lr)<1e-15 for x in rates),rates
        trainer.lr_scheduler.load_state_dict(dict(base_lrs=[1e-6]*2,last_epoch=950,
            verbose=False,_step_count=951,_get_lr_called_within_step=False,
            _last_lr=[lr]*2,lr_lambdas=[{},{}]))
        print('RESUME950',engine.global_steps,engine.train_batch_size(),rates,flush=True)
    trainer._load_optimizer_and_scheduler=restore950
"""
p.write_text(src.replace(key,patch+key))
PY
mkdir train
sha256sum command.sh code/src/grpo/grpo.py checkpoint-950/trainer_state.json >resume.sha256
ppu-smi | grep 'No running processes found'
"$PYTHON_EXEC" -u "$code/tools/guard_grpo_checkpoints.py" "$d/train" --ranks 8 --final-step 1569 --interval 10 >guard.log 2>&1 &
guard=$!
cd "$w/fp4-post"
if bash "$d/command.sh" >"$d/run.log" 2>&1; then wait "$guard"; else kill "$guard" || true; exit 1; fi
