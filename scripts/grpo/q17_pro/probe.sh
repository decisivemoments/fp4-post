set -euo pipefail
d=$(realpath "$1")
cd "$d/code"
.conda-fp4/bin/python "$d/adapt.py"
.conda-fp4/bin/python -m py_compile src/grpo/{observe,grpo,fixed_svd}.py
sha256sum src/grpo/{observe,grpo,fixed_svd}.py scripts/grpo/run_native_{small_fast,fixed_study}.sh > "$d/code.sha256"
for a in B D; do
    mkdir "$d/$a"
    tmux new-session -d -s "q17-nt-$a-probe" "bash $d/run.sh $d $a probe >$d/$a/probe.log 2>&1"
done
