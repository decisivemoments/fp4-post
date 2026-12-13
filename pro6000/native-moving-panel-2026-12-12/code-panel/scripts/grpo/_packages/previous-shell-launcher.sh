#!/usr/bin/env bash
set -euo pipefail

root=${1:?Supply panel output root}
lane=${2:?Supply qwen or math}
stop_at=${3:-2026-12-13T10:00:00+08:00}
deadline=$(date -d "$stop_at" +%s)
models=/cfs/users/zhangjunyi/fp4-post-models
previous=outputs/grpo/native-small-fast-2026-12-12
modes=(moving_mean_16 moving_mean_64_w_svd)

note() { printf '%s %s\n' "$(date -Is)" "$*"; }
wait_session() {
    note "wait for tmux session $1"
    while tmux has-session -t "=$1" 2>/dev/null; do sleep 15; done
}

wait_model() {
    local name=$1 marker
    while (( $(date +%s) < deadline )); do
        for marker in "$models/$name"/.{huggingface,modelscope}-ready; do
            if [[ -s "$marker" ]]; then
                note "$name verified at $marker"
                return
            fi
        done
        sleep 20
    done
    note "$name weights did not become ready before $stop_at"
    return 1
}

run_arm() {
    local name=$1 directory=$2 index=$3 gpus=$4 sizes=$5 target=$6 resume=$7 schedule=$8
    local output="$root/$directory/${modes[$index]}"
    if [[ "$resume" == true ]]; then
        sizes=$(cat "$output/working-size")
    fi
    note "start $name ${modes[$index]} target=$target resume=$resume gpus=$gpus sizes=$sizes"
    CUDA_VISIBLE_DEVICES="$gpus" GRPO_MAX_STEPS="$target" GRPO_SAVE_ONLY_MODEL=false \
        GRPO_SAVE_STEPS=10 GRPO_RESUME="$resume" GRPO_LR_SCHEDULER="$schedule" \
        bash scripts/grpo/run_native_small_fast.sh "$output" "$models/$name" "${modes[$index]}" "$sizes" \
        >> "$root/$directory-${modes[$index]}.log" 2>&1
}

pair() {
    local name=$1 directory=$2 target=$3 resume=$4 sizes=$5
    local p q failed=0
    run_arm "$name" "$directory" 0 1,2 "$sizes" "$target" "$resume" constant &
    p=$!
    run_arm "$name" "$directory" 1 3,4 "$sizes" "$target" "$resume" constant &
    q=$!
    wait "$p" || failed=1
    wait "$q" || failed=1
    return "$failed"
}

estimate() {
    .conda-fp4/bin/python - "$1" "$2" <<'PY'
import re
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
rates = []
for path in root.glob("batch-*/train*.log"):
    values = [float(v) for v in re.findall(r"'step_time': ([0-9.]+)", path.read_text(errors="replace"))]
    if values:
        rates.append(statistics.median(values[-5:]))
print(int(max(rates, default=float(sys.argv[2])) + 1))
PY
}

wait_session native-moving-svd-smoke
grep -q SVD_G4_GRAD_OK "$root/svd-graph-parity.log"

if [[ "$lane" == qwen ]]; then
    wait_session native-small-moving-05
    names=(Qwen3-0.6B Qwen3-1.7B)
    dirs=(qwen3-06 qwen3-17)
    sizes=(64:128,32:128,32:64,16:64 32:64,16:64,16:32)
    done_steps=(0 0)

    for i in 0 1; do
        if wait_model "${names[$i]}" &&
            pair "${names[$i]}" "${dirs[$i]}" 20 false "${sizes[$i]}"; then
            done_steps[$i]=20
        else
            note "${names[$i]} initial pair failed"
        fi
    done
    while :; do
        advanced=false
        for i in 0 1; do
            (( done_steps[i] > 0 )) || continue
            dir="$root/${dirs[$i]}"
            a=$(estimate "$dir/${modes[0]}" 160)
            b=$(estimate "$dir/${modes[1]}" 220)
            rate=$(( a > b ? a : b ))
            remaining=$((deadline - $(date +%s)))
            for extra in 20 10; do
                if (( remaining > extra * rate * 12 / 10 + 300 )); then
                    target=$((done_steps[i] + extra))
                    if pair "${names[$i]}" "${dirs[$i]}" "$target" true "${sizes[$i]}"; then
                        done_steps[$i]=$target
                        advanced=true
                    else
                        note "${names[$i]} resume to $target failed"
                        done_steps[$i]=0
                    fi
                    break
                fi
            done
        done
        [[ "$advanced" == true ]] || break
    done
    note "Qwen lane complete, step counts ${done_steps[*]}"
elif [[ "$lane" == math ]]; then
    wait_session native-moving-math15
    name=Qwen2.5-Math-1.5B
    sizes=32:64,16:64,16:32
    if [[ -s "$root/math15-moving16/working-size" ]]; then
        sizes=$(cat "$root/math15-moving16/working-size")
    fi
    run_arm "$name" math15-initial 1 6,7 "$sizes" 20 false linear
    a=$(estimate "$root/math15-moving16" 160)
    b=$(estimate "$root/math15-initial/${modes[1]}" 220)
    # The original Math direct job saved model weights only. Start both longer arms
    # together from the original checkpoint so the optimizer histories match.
    if (( deadline - $(date +%s) > 20 * (a+b) * 12 / 10 + 300 )); then
        run_arm "$name" math15-long 0 6,7 "$sizes" 20 false constant
        run_arm "$name" math15-long 1 6,7 "$sizes" 20 false constant
        steps=20
        while :; do
            remaining=$((deadline - $(date +%s)))
            if (( remaining > 20 * (a+b) * 12 / 10 + 300 )); then
                extra=20
            elif (( remaining > 10 * (a+b) * 12 / 10 + 300 )); then
                extra=10
            else
                break
            fi
            steps=$((steps+extra))
            run_arm "$name" math15-long 0 6,7 "$sizes" "$steps" true constant
            run_arm "$name" math15-long 1 6,7 "$sizes" "$steps" true constant
            a=$(estimate "$root/math15-long/${modes[0]}" "$a")
            b=$(estimate "$root/math15-long/${modes[1]}" "$b")
        done
        note "Math matched long arms complete at $steps steps"
    fi
    note "Math lane complete"
else
    exit 2
fi
