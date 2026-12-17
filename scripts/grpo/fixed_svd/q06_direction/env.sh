set -eo pipefail
[[ -n "$TMUX" && $(hostname) == "${4:?expected hostname}" ]]
w=$1
export PROBE_ROOT=$(realpath "$2") PROBE_BASE="$w/Qwen3-0.6B"
cd "$w"
source runtime/activate-fp4-ppu.sh
cd "$PROBE_ROOT"
code=$PWD/code
p=$PWD/scripts/grpo/fixed_svd/q06_direction
python=$w/runtime/envs/fp4-ppu/bin/python
export PYTHONPATH="$code/src:$code/src/grpo:$code:$w/fp4-post/outputs/grpo/ppu-qad-qwen3-0p6-2026-12-11/dependencies/tb-python:/tmp/fp4-qad-20261211-deps:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR=$(mktemp -d /tmp/ppuq06dir.XXXXXXXX)
idle(){ ppu-smi | grep -F 'No running processes found' >/dev/null; }
workers(){
    local stage=$1 file=$2 status=0
    shift 2
    local jobs=()
    for i in {0..7}; do
        CUDA_VISIBLE_DEVICES=$i "$python" -u "$p/$file" "$i" "$@" > "$stage-$i.log" 2>&1 &
        jobs+=($!)
    done
    for pid in "${jobs[@]}"; do wait "$pid" || status=1; done
    return "$status"
}
