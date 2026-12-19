set -euo pipefail
d=$(realpath "$1")
export ABLATION_ARM=$2
case "$2" in
 B) export CUDA_VISIBLE_DEVICES=4,5,6,7; mode=direct ;;
 D) export CUDA_VISIBLE_DEVICES=0,1,2,3; mode=moving_mean_64_w_svd ;;
 *) exit 2 ;;
esac
export ACTIVE_PROFILE="$d/kall.pt" ALL_PROFILE="$d/kall.pt"
export TZ=Asia/Shanghai PYTORCH_ALLOC_CONF=expandable_segments:True
export GRPO_SAVE_STEPS=10 GRPO_SAVE_ONLY_MODEL=false GRPO_RESUME=false GRPO_LR_SCHEDULER=constant
cd "$d/code"
sha256sum -c "$d/calibration.sha256"
run() {
    local folder=$1 m=$2
    mkdir "$folder"
    echo "$(date -Is) arm=$ABLATION_ARM GPU=$CUDA_VISIBLE_DEVICES steps=$GRPO_MAX_STEPS"
    bash scripts/grpo/run_native_small_fast.sh "$folder" /cfs/users/zhangjunyi/fp4-post-models/Qwen3-1.7B "$mode" "$m:64"
}
if [[ $3 == probe ]]; then
    export GRPO_MAX_STEPS=3
    for m in 16 8 32; do
        out="$d/$2/probe-$m"
        if ! run "$out" "$m"; then
            grep -Eqi 'OutOfMemoryError|CUDA out of memory|CUBLAS_STATUS_ALLOC_FAILED' "$out/batch-$m-rollout-64/train.log" || exit 1
        fi
    done
    echo "$(date -Is) PROBES_DONE"
else
    export GRPO_MAX_STEPS=1000
    run "$d/$2/main" "$3"
fi
