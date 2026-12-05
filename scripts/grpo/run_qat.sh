#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export QAT_BATCH_SIZE="${QAT_BATCH_SIZE:-32}"
export QAT_GRAD_ACCUM="${QAT_GRAD_ACCUM:-8}"
export QAT_SAVE_STEPS="${QAT_SAVE_STEPS:-100}"
export QAT_OUTPUT_DIR="${QAT_OUTPUT_DIR:-outputs/grpo/Qwen2_5-0.5B-instruct-fp4}"

exec bash "${SCRIPT_DIR}/run_experiment.sh" qat full qwen2_0_5b
