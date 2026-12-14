#!/usr/bin/env bash
set -euo pipefail
repo=/home/zhangjunyi/pro/fp4-post
cd "$repo"
root=$(cd "$1" && pwd -P)
action=$2
panel="$repo/outputs/grpo/native-moving-panel-2026-12-12"
previous="$panel/qwen3-06/moving_mean_64_w_svd/resume-200-to-2253-save10"
batch=batch-32-rollout-128
ck="$previous/$batch/train/checkpoint-200"
source_panel="$repo/outputs/grpo/qwen06-step0-quality-2026-12-14"
code="$root/code"
if [[ "$action" == prepare ]]; then
    mkdir "$code"
    cp -a "$panel/code-panel/." "$code/"
    cp "$source_panel/profile.pt" "$root/"
    cp "$source_panel"/code/{qwen06_step0_panel,probe_native_grpo_ratio,eval_native_fixed_grpo}.py "$code/"
    cp "$root/fixed_svd.py" "$code/src/grpo/"
    cp "$previous/checkpoint-guard.py" "$root/"
    (cd "$code"; .conda-fp4/bin/python "$root/patch_snapshot.py")
    for recipe in mean64 amax; do
        output="$root/$recipe/$batch/train"
        mkdir -p "$output"
        ln -s "$ck" "$output/checkpoint-200"
        "$code/.conda-fp4/bin/python" - "$root" "$ck" <<'PY'
import runpy, sys, json
from pathlib import Path
root, ck = map(Path, sys.argv[1:])
assert runpy.run_path(str(root/'checkpoint-guard.py'))['signature'](ck, 200, 2)
state = json.loads((ck/'trainer_state.json').read_text())
assert state['save_steps'] == 10 and state['train_batch_size'] == 32
PY
    done
    printf 'baseline=%s\ncalibration=%s\ncheckpoint=%s\n' "$panel/code-panel" "$source_panel" "$ck" >>"$root/source.txt"
    (cd "$root"; sha256sum *.py *.sh profile.pt; find code/src code/scripts code/configs -type f ! -name '*.pyc' -print0 | sort -z | xargs -0 sha256sum) >"$root/sha256"
    exit 0
fi
recipe=$3
case "$recipe" in
    mean64) export CUDA_VISIBLE_DEVICES=1,2 ;;
    amax) export CUDA_VISIBLE_DEVICES=6,7 ;;
    *) exit 2 ;;
esac
run="$root/$recipe"
export FIXED_SVD_RECIPE="$recipe" FIXED_SVD_PROFILE="$root/profile.pt"
export TZ=Asia/Shanghai PYTORCH_ALLOC_CONF=expandable_segments:True
case "$action" in
    smoke|eval)
        export PATH="$code/.conda-fp4/bin:$PATH"
        export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
        export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
        export PYTHONPATH="$code:$code/src:$code/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
        export METIS_NATIVE_FP4_QUANTIZER=te HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
        if [[ "$action" == smoke ]]; then
            CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%,*}" python -u "$root/smoke.py" "$root" "$ck" "$recipe" >"$run/smoke.log" 2>&1
        else
            python -u "$root/eval.py" "$root" "$recipe" "$source_panel/previous.json" >>"$run/eval.log" 2>&1
        fi
        ;;
    train)
        grep -q "^PASS $recipe " "$run/smoke.log"
        cd "$code"
        export GRPO_MAX_STEPS=450 GRPO_SAVE_STEPS=10 GRPO_SAVE_ONLY_MODEL=false
        export GRPO_RESUME=true GRPO_LR_SCHEDULER=constant
        printf '%s %s GPUs=%s fixed_svd=%s profile=%s\n' "$(date -Is)" "$action" "$CUDA_VISIBLE_DEVICES" "$recipe" "$FIXED_SVD_PROFILE" >> "$run/queue.log"
        bash scripts/grpo/run_native_small_fast.sh "$run" \
            /cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B moving_mean_64_w_svd 32:128 >>"$run/queue.log" 2>&1
        ;;
    guard)
        exec "$code/.conda-fp4/bin/python" -u "$root/checkpoint-guard.py" "$run/$batch/train" --ranks 2 --final-step 450 >> "$run/guard.log" 2>&1
        ;;
    *) exit 2 ;;
esac
