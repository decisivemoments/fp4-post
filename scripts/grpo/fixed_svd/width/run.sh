#!/usr/bin/env bash
set -euo pipefail
d=$(realpath "$1")
code=$d/code
export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$d:$code:$code/src:$code/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages"
export METIS_NATIVE_FP4_QUANTIZER=te HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export TZ=Asia/Shanghai PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=""
if [[ ${2:-} == check ]]; then
    "$code/.conda-fp4/bin/python" - "$d" <<'PY'
from pathlib import Path
import sys, json, inspect
import measure
sys.path.append('/tmp/fp4-evalscope-1.15.1')
import eval_native_downstream
p = Path(sys.argv[1])
assert 'width' in inspect.signature(measure.install).parameters
assert len(set(json.loads((p/'manifest.json').read_text())['panel']))==256
if (p/'step0').exists():
    assert measure.CK is None and not (p/'checkpoint-200').exists()
    assert all((p/f'k{w}.pt').exists() for w in measure.WIDTHS)
    assert measure.recipe('bf16') == ('bf16', None)
else:
    assert json.loads((p/'checkpoint-200/trainer_state.json').read_text())['global_step']==200
assert 'svd_kall' in inspect.getsource(eval_native_downstream.main)
print(measure.install.__module__, measure.load_eval_model.__module__, 'imports and inputs OK')
PY
else
    exec "$code/.conda-fp4/bin/python" -u "$d/dispatch.py" "$d"
fi
