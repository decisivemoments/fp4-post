set -eo pipefail
export WORK=$1 MATCHED=1 TOKENIZERS_PARALLELISM=false
source "$2/scripts/grpo/fixed_svd/q17_probe/env.sh" "$@"
export PYTHONPATH="$p:$PYTHONPATH"
trap 'rc=$?; echo "$(date -Is) exit $rc"' EXIT
sha256sum -c inputs.sha256
sha256sum -c audit.sha256
idle
echo "$(date -Is) generate"
workers generate ../rescore/matched.py
sha256sum panel-?.json >panel.sha256
echo "$(date -Is) rescore"
CUDA_VISIBLE_DEVICES="" "$python" -u "$p/../rescore/matched.py" score
CUDA_VISIBLE_DEVICES="" "$python" -u "$p/../rescore/check.py"
echo "$(date -Is) gradient"
PPU_REPLAY=1 bash "$p/../rescore/run.sh" "$w" "$PROBE_ROOT" grad 0.6 0 64 8 4
