set -euo pipefail
d=$(realpath "$1")
cd "$d/code"
.conda-fp4/bin/python "$d/reward_check.py" > "$d/reward.log"
while tmux has-session -t =q17-nt-cal 2>/dev/null; do sleep 3; done
test -s "$d/calibration.sha256"
grep -q 'NONTHINKING_OK 256' "$d/prepare.log"
bash "$d/probe.sh" "$d"
while tmux has-session -t =q17-nt-B-probe 2>/dev/null || tmux has-session -t =q17-nt-D-probe 2>/dev/null; do
    nvidia-smi --query-gpu=timestamp,index,memory.free,utilization.gpu --format=csv,noheader,nounits >>"$d/gpu.csv"
    sleep 2
done
bash "$d/main.sh" "$d" >"$d/selection.log" 2>&1
