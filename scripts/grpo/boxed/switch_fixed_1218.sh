#!/bin/bash
set -eo pipefail
w=$1
j=$(realpath "$(dirname "$0")")
b=$w/fp4-post/outputs/grpo/ppu-deepmath-boxed-1216
z=$(dirname "$j")
cd "$j"
role=$(basename "$j")
[[ $(hostname) == "$role"--* && -n $TMUX && ! -e batch-64 && ! -e switch.log ]]
py=$w/runtime/envs/fp4-ppu/bin/python
trap 'rc=$?; echo "$(date -Is) exit $rc"' EXIT
echo "$(date -Is) $(hostname) $(cat commit)"
cal=$z/test/cal
case $role in
  post1) arm=hadamard; model=Qwen3-0.6B; cal=$b/cal-0.6; mb=32 ;;
  test) arm=hadamard; model=Qwen2.5-Math-1.5B; mb=16 ;;
  kvcache4) arm=direct; model=Qwen2.5-Math-1.5B; mb=16
    while [[ ! -f $cal/ready ]]; do echo "$(date -Is) waiting for Math profile"; sleep 20; done ;;
  *) exit 2 ;;
esac
if [[ $role != test ]]; then (cd "$cal"; sha256sum -c kall.sha256); fi
PYTHONPATH=$j/code/tools "$py" -u code/scripts/grpo/boxed/switch.py switch >switch.log 2>&1
for i in {1..90}; do
    if ppu-smi |grep 'No running processes found' >/dev/null; then break; fi
    sleep 2
done
ppu-smi |grep 'No running processes found'
if [[ $role == test ]]; then
  (
  cd "$w"; source runtime/activate-fp4-ppu.sh; cd "$j"
  export PYTHONPATH="$j/code/src:$j/code/src/grpo:$j/code:${PYTHONPATH:-}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  mkdir cal
  ln -s "$b/train-data" train-data
  cp "$b/preflight/calibration.json" cal/manifest.json
  "$py" -c 'from boxed_guard import validate,check_file,CAL; validate("train-data"); from pathlib import Path; check_file(Path("cal/manifest.json"),CAL)'
  script=$j/code/scripts/grpo/fixed_svd/q17_calibrate.py
  echo "$(date -Is) collecting 256 prompts"
  pids=()
  for i in {0..7}; do
    CUDA_VISIBLE_DEVICES=$i "$py" -u "$script" cal "$w/$model" "$i" >"cal/$i.log" 2>&1 &
    pids+=("$!")
  done
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; echo "$(date -Is) worker $pid finished"; done
  [[ $failed == 0 ]]
  "$py" -u "$script" cal "$w/$model" merge
  cd cal; sha256sum kall.pt |tee kall.sha256; date -Is >ready
  )
fi
bash "$j/code/scripts/grpo/boxed/fixed_baseline.sh" "$w" "$arm" "$model" "$cal" "$mb" run
