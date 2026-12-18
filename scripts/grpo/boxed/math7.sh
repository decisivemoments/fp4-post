#!/bin/bash
set -eo pipefail
w=$1
root=$(realpath "$2")
code=$root/code
base=$w/fp4-post/outputs/grpo/ppu-deepmath-boxed-1216
[[ -n "$TMUX" && $(hostname) == post3--* && ! -e "$root/batch-64" ]]
cd "$w"
source runtime/activate-fp4-ppu.sh
cd "$root"
python=$w/runtime/envs/fp4-ppu/bin/python
export PYTHON_EXEC=$python PATH="$(dirname "$python"):$PATH"
export PYTHONPATH="$code/src:$code/src/grpo:$code:$base/../ppu-qad-qwen3-0p6-2026-12-11/dependencies/tb-python:/tmp/fp4-qad-20261211-deps:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false NCCL_DEBUG=WARN
export TRITON_CACHE_DIR=$(mktemp -d /tmp/aligned.XXXXXXXX)
trap 'rc=$?; echo "$(date -Is) exit $rc"' EXIT
echo "$(date -Is) $(hostname) $(cat commit)"
model=$w/Qwen2.5-Math-7B
cal=$code/scripts/grpo/fixed_svd/q17_calibrate.py
mkdir -p cal
if [[ ! -e train-data ]]; then ln -s "$base/train-data" train-data; fi
cp "$base/preflight/calibration.json" cal/manifest.json
cp "$base/test/code/zero2-fp32-communication.json" "$code/"
cp "$base/test/code/configs/grpo/multi_gpu_ds.yaml" "$code/configs/grpo/"

cp "$base/test/batch-64/command.sh" original.sh
"$python" -u "$cal" cal "$model" -1
"$python" - "$base" "$root" <<'PY'
import sys,shlex,json
from pathlib import Path
from boxed_guard import validate,CAL,check_file
b,r=map(Path,sys.argv[1:])
assert validate(b/'train-data')==100435
check_file(b/'preflight/calibration.json',CAL)
assert json.loads((r/'cal/manifest.json').read_text())['calibration']==json.loads((b/'preflight/calibration.json').read_text())['calibration']
args=shlex.split(Path('original.sh').read_text())
assert args[args.index('--max_steps')+1]=='1569'
assert args[args.index('--metis_native_fixed_mode')+1]=='fixed_all_w_svd_qdq'
args=[s.replace(str(b/'test')+'/',str(r)+'/') for s in args]
assert args[args.index('--output_dir')+1]==str(r/'batch-64/train')
from grpo import custom_accuracy_reward
from boxed_guard import check_reward
from qwen_protocol import align_positions
import torch
check_reward(custom_accuracy_reward)
kw={'attention_mask':torch.tensor([[0,0,1,1,1],[0,1,1,1,1]])}
align_positions(torch.nn.Identity(), (), kw)
assert kw['position_ids'].tolist()==[[1,1,0,1,2],[1,0,1,2,3]]
model=b.parents[3]/'Qwen2.5-Math-7B'
cfg=json.loads((model/'config.json').read_text())
assert (cfg['model_type'],cfg['hidden_size'],cfg['num_hidden_layers'],cfg['eos_token_id'])==('qwen2',3584,28,151643)
print('BOXED_REWARD_POSITION_BASE_OK', model)
for flag,value in {'model_name_or_path':str(model),'per_device_train_batch_size':'4',
                   'gradient_accumulation_steps':'16','steps_per_generation':'16'}.items():
    args[args.index('--'+flag)+1]=value
args+=['--metis_aligned_forward','true','--metis_aligned_backward','true']
Path('command.sh').write_text(shlex.join(args)+'\n')
PY
if [[ ${3:-} == prepare ]]; then echo PREPARED; exit 0; fi
[[ ${3:-} =~ ^(run|profiled)$ && ! -e cal/kall.pt ]]
ppu-smi >devices.log
grep 'No running processes found' devices.log
if [[ $3 == run ]]; then
    pids=()
    for i in {0..7}; do
        CUDA_VISIBLE_DEVICES=$i "$python" -u "$cal" cal "$model" "$i" >"cal/$i.log" 2>&1 &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; echo "$(date -Is) calibration worker $pid finished"; done
    [[ $failed == 0 ]]
fi
"$python" -u "$cal" cal "$model" merge
cp cal/{kall.pt,manifest.json} .
unset MATH7_BATCH_PROBE
"$python" -u "$code/scripts/grpo/boxed/math7_probe.py" "$w/fp4-post"
find code -type f ! -name '*.pyc' -print0 | sort -z | xargs -0 sha256sum >inputs.sha256
sha256sum kall.pt manifest.json original.sh command.sh commit >>inputs.sha256
sha256sum -c inputs.sha256 >checked.log
ppu-smi | grep 'No running processes found'
mkdir -p batch-64/train
cp command.sh batch-64/
echo "$(date -Is) start 1569 steps"
"$python" -u "$code/tools/guard_grpo_checkpoints.py" "$root/batch-64/train" --ranks 8 --final-step 1569 --interval 10 >guard.log 2>&1 &
guard=$!
cd "$w/fp4-post"
if bash "$root/command.sh" >"$root/batch-64/run.log" 2>&1; then
    wait "$guard"
else
    kill "$guard" || true
    exit 1
fi
