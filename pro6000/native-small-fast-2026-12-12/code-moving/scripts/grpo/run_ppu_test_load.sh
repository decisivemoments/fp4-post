#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the shared workspace}
output=${2:?Pass an unused output directory under outputs/grpo}
duration=${3:-600}
size=${4:-16384}
case "$(hostname)" in test--*) ;; *) exit 2 ;; esac
test -n "${TMUX:-}"
case "$output" in outputs/grpo/*) ;; *) exit 2 ;; esac
[[ "$duration" =~ ^[1-9][0-9]*$ && "$size" =~ ^[1-9][0-9]*$ ]]
cd "$workspace/fp4-post"
ppu-smi | grep -F 'No running processes found' >/dev/null
mkdir -p "$(dirname "$output")"
mkdir "$output"
printf '%q ' bash "$0" "$workspace" "$output" "$duration" "$size" > "$output/command.sh"
printf '\n' >> "$output/command.sh"
output=$(realpath "$output")
exec >> "$output/run.log" 2>&1
printf 'start=%s node=%s duration_s=%s matrix_size=%s dtype=bfloat16\n' "$(date -Is)" "$(hostname)" "$duration" "$size"

cd "$workspace"
source runtime/activate-fp4-ppu.sh
python="$workspace/runtime/envs/fp4-ppu/bin/python"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

monitor() {
    while true; do
        date -Is
        ppu-smi
        sleep 5
    done
}
monitor >> "$output/ppu-smi.log" 2>&1 &
monitor_pid=$!
trap 'status=$?; kill "$monitor_pid" 2>/dev/null || true; printf "exit_time=%s exit_status=%s\n" "$(date -Is)" "$status"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

cat > "$output/gemm.py" <<'PY'
import os
import sys
import time

import torch


duration, size = map(int, sys.argv[1:])
rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
device = torch.device("cuda", rank)
dtype = torch.bfloat16
a = torch.full((size, size), 0.5, dtype=dtype, device=device)
b = torch.full_like(a, 2)
out = torch.empty_like(a)

torch.mm(a, b, out=out)
torch.cuda.synchronize()
assert out[0, 0].item() == torch.tensor(size, dtype=dtype).item()
start = time.monotonic()
last_report = start
iterations = 0
print(f"rank={rank} started", flush=True)
while True:
    for _ in range(8):
        torch.mm(a, b, out=out)
    torch.cuda.synchronize()
    iterations += 8
    now = time.monotonic()
    elapsed = now - start
    if now - last_report >= 30 or elapsed >= duration:
        print(f"rank={rank} elapsed_s={elapsed:.1f}/{duration} gemms={iterations}", flush=True)
        last_report = now
    if elapsed >= duration:
        break
PY

"$python" -m torch.distributed.run --standalone --nproc-per-node 8 "$output/gemm.py" "$duration" "$size"
