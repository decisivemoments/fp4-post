#!/bin/bash
# Run inside the target PPU tmux. Stage a fresh archive in ROOT/code first.
set -eo pipefail
w=$(realpath "$1")
r=$(realpath "$(dirname "$0")")
z=$w/fp4-post/outputs/grpo/ppu-baselines-1218
role=$(basename "$r")
[[ -n $TMUX && $(hostname) == "$role"--* && ! -e "$r/batch-64" ]]
[[ $role == test || $role == kvcache4 ]]
cd "$r"
echo "$(date -Is) $(hostname) $(cat commit)"
py=$w/runtime/envs/fp4-ppu/bin/python
if [[ $2 == prepare ]]; then
    bash code/scripts/grpo/boxed/fixed_baseline.sh "$w" hadamard Qwen2.5-Math-1.5B "$z/test/cal" 16 prepare
    echo "d29759b343df1632758a1e31a340e2daf6db8bae7eefe413158f6f755f8ab469  kall.pt" | sha256sum -c -
    "$py" - "$role" <<'PY'
import shlex,sys,torch
from pathlib import Path
a=shlex.split(Path('command.sh').read_text())
assert a[a.index('--model_name_or_path')+1].endswith('/Qwen2.5-Math-1.5B')
p=torch.load('kall.pt',map_location='cpu',weights_only=True)
assert len(p)==112 and all(torch.isfinite(m).all() and 0<float(c)<float('inf') for m,raw,c in p.values())
if sys.argv[1]=='test':
    for k,v in [('metis_enable_forward_svd','true'),('metis_native_fixed_mode','fixed_all_w_svd_qdq'),('metis_enable_nv_recipe','false')]:
        a[a.index('--'+k)+1]=v
    a.extend('--metis_forward_svd_rank 64 --metis_aligned_forward true --metis_aligned_backward true'.split())
Path('planned.sh').write_text(shlex.join(a)+'\n')
print('PLAN_OK',sys.argv[1],a[a.index('--metis_native_fixed_mode')+1])
PY
    exit
fi
[[ $2 == switch && -s planned.sh && ! -e switched ]]
cd "$w"
source runtime/activate-fp4-ppu.sh
cd "$r"
export PYTHON_EXEC=$py PATH="$(dirname "$py"):$PATH" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$r/code/tools:$r/code/src:$r/code/src/grpo:$r/code:$z/../ppu-qad-qwen3-0p6-2026-12-11/dependencies/tb-python:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false NCCL_DEBUG=WARN
export TRITON_CACHE_DIR=$(mktemp -d /tmp/math15.XXXXXXXX)
trap 'rc=$?; echo "$(date -Is) exit $rc"' EXIT
"$py" -u - "$z" "$role" <<'PY'
import os,sys,time,signal,shlex
from pathlib import Path
from guard_grpo_checkpoints import signature
z,role=Path(sys.argv[1]),sys.argv[2]
old=z/role
def launcher():
    hits=[]
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try: args=f.read_bytes().decode(errors='replace').split('\0')
        except OSError: continue
        if 'accelerate.commands.launch' in args and args[1:-1]==shlex.split((old/'command.sh').read_text())[1:]:
            hits.append(int(f.parent.name))
    return hits
pid,=launcher()
def ck(host):
    return z/host/'batch-64/train/checkpoint-20'
for i in range(120):
    assert launcher()==[pid]
    ok=signature(ck(role),20,8)
    if ok and 'confirmed checkpoint-20' in (old/'guard.log').read_text():
        time.sleep(2)
        assert ok==signature(ck(role),20,8) and launcher()==[pid]
        print(time.ctime(),role,pid,ck(role))
        os.kill(pid,signal.SIGTERM)
        break
    if not i%6: print(time.ctime(),'waiting for complete checkpoint-20',role)
    time.sleep(10)
else: raise TimeoutError(role)
for i in range(90):
    if not launcher():break
    time.sleep(2)
else:raise TimeoutError('launcher')
Path('switched').write_text(time.ctime())
cmd=Path('planned.sh').read_text().strip()
if role=='kvcache4':
    for i in range(120):
        if Path('../test/switched').exists() and signature(ck('test'),20,8):break
        if not i%6: print(time.ctime(),'waiting for test')
        time.sleep(10)
    else:raise TimeoutError('test')
    cmd+=' --resume_from_checkpoint '+shlex.quote(str(ck('test')))
Path('command.sh').write_text(cmd+'\n')
PY
for i in {1..90}; do
    if ppu-smi | grep -q 'No running processes found'; then break; fi
    sleep 2
done
ppu-smi | grep 'No running processes found'
mkdir -p batch-64/train
cp command.sh batch-64/
"$py" -u code/tools/guard_grpo_checkpoints.py "$r/batch-64/train" --ranks 8 --final-step 1569 --interval 10 >guard.log 2>&1 &
guard=$!
echo "$(date -Is) start $role"
cd "$w/fp4-post"
if bash "$r/command.sh" >"$r/batch-64/run.log" 2>&1; then wait "$guard"; else kill "$guard" || true; exit 1; fi
