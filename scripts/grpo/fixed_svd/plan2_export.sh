#!/usr/bin/env bash
set -eo pipefail
[[ $(git branch --show-current) == codex/fp4-thesis-diagnostics ]]
w=$1
rev=$(git rev-parse "$2")
b="$w/fp4-post/outputs/grpo/ppu-32way-direct-and-grpo-2026-12-13"
src=$b/fixed-all-svd-test-20261215
pairs=(post1:B-off post3:D-default test:D-off)
if [[ ${3:-} == kvcache4 ]]; then
    pairs=(kvcache4:B-default)
elif [[ ${3:-} == kvcache3 ]]; then
    pairs=(kvcache3:D-gradmean-off)
elif [[ ${3:-} == probe ]]; then
    pairs=(kvcache3:D-probe-off)
elif [[ -n ${3:-} ]]; then
    exit 2
fi
for pair in "${pairs[@]}"; do
    role=${pair%:*}
    arm=${pair#*:}
    root=$b/plan2-$role-$arm-1216
    mkdir "$root"
    mkdir "$root/code"
    git archive 009861d src configs/grpo/multi_gpu_ds.yaml scripts/grpo/run_ppu_qwen06_grpo.sh scripts/grpo/fixed_svd/ppu_smoke.py | tar xf - -C "$root/code"
    git archive "$rev" scripts/grpo/fixed_svd/{plan2_prepare.py,align_q06_snapshot.py,plan2_start.sh,plan2_export.sh} | tar xf - -C "$root/code"
    if [[ $arm == D-probe-off ]]; then
        git archive "$rev" scripts/grpo/fixed_svd/probe_g4.py | tar xf - -C "$root/code"
    fi
    git rev-parse 009861d "$rev" > "$root/source-commit.txt"
    if [[ $role == kvcache4 ]]; then
        git archive "$rev" tools/guard_grpo_checkpoints.py | tar xf - -C "$root/code"
    fi
    cp "$src/kall.pt" "$root/"
    cp "$src/inputs.sha256" "$root/original.sha256"
    cp "$src/code/zero2-fp32-communication.json" "$root/code/"
    (
        cd "$root"
        sha256sum -c original.sha256
        echo 'cc5465523afbe95185dd4699e9f4603ca464b8bc21ffb1a2c965d5087284ba29  kall.pt' | sha256sum -c -
        python3 code/scripts/grpo/fixed_svd/plan2_prepare.py code "$arm"
        python3 -m py_compile code/src/grpo/{grpo,q06_positions}.py code/src/Metis/Metis/bitlinear.py code/scripts/grpo/fixed_svd/ppu_smoke.py
        bash -n code/scripts/grpo/run_ppu_qwen06_grpo.sh
        sha256sum $(awk '{print $2}' original.sha256) code/src/grpo/q06_positions.py code/scripts/grpo/fixed_svd/plan2_start.sh code/src/Metis/Metis/quant.py >inputs.sha256
        printf 'bash %q %q %q %q >>%q 2>&1\n' "$root/code/scripts/grpo/fixed_svd/plan2_start.sh" "$w" "$root" "$role" "$root/start.log" > start.sh
        if [[ $arm == D-probe-off ]]; then sha256sum code/scripts/grpo/fixed_svd/probe_g4.py >> inputs.sha256; fi
        echo "prepared $root"
    )
done
