#!/usr/bin/env bash
set -euo pipefail
case "${QAD_EVAL_ROLLOUT_BATCH:?}" in
    4) QAD_EVAL_ROLLOUT_BATCH=16 ;;
    2) QAD_EVAL_ROLLOUT_BATCH=8 ;;
    1) QAD_EVAL_ROLLOUT_BATCH=2 ;;
    *) exit 2 ;;
esac
export QAD_EVAL_ROLLOUT_BATCH
printf 'Effective evaluation batches kl=%s rollout=%s\n' "$QAD_EVAL_KL_BATCH" "$QAD_EVAL_ROLLOUT_BATCH"
exec bash "$(dirname "$0")/run_ppu_qad_heldout_driver.sh" "$@"
