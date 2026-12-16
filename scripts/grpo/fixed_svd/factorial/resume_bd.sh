#!/usr/bin/env bash
# Run the archived Pro B or D arm with a fresh output directory and intact step 450.
set -euo pipefail
export TZ=Asia/Shanghai
src=$(realpath outputs/grpo/qwen06-fixed-full-factorial-2026-12-15)
r=$(realpath "$1")
export ABLATION_ARM=$2
case "$2" in
    B) export CUDA_VISIBLE_DEVICES=1,2; mode=direct ;;
    D) export CUDA_VISIBLE_DEVICES=6,7; mode=moving_mean_64_w_svd ;;
    *) exit 2 ;;
esac
ck=$src/$2/batch-16-rollout-128/train/checkpoint-450
out=$r/$2/batch-16-rollout-128/train
[[ -n ${TMUX:-} && ! -e $r/code && ! -e $r/$2 ]]
[[ $(cat "$src/commit") == ad68e2f2046d7254c90c5e58d8f96bd10a4dce68 ]]
(cd "$src"; sha256sum -c inputs.sha256)
cp -a "$src/code" "$r/code"
cp "$src"/{kall.pt,checkpoint-guard.py,inputs.sha256,commit} "$r/"
cd "$r"
code/.conda-fp4/bin/python - "$ck" <<'PY'
from pathlib import Path
import json, runpy, sys
ck = Path(sys.argv[1])
assert runpy.run_path('checkpoint-guard.py')['signature'](ck, 450, 2)
st = json.loads((ck/'trainer_state.json').read_text())
assert (st['global_step'], st['max_steps'], st['train_batch_size'], st['save_steps']) == (450,450,16,10)
assert st['log_history'][-1]['learning_rate'] == 1e-6
p = Path('code/src/grpo/observe.py')
s = p.read_text()
for before, after in [
    ('8,8,1,450)', '8,8,1,1000)'),
    ('eta=(450-step)*elapsed/step', 'eta=(1000-step)*elapsed/(step-450)'),
    ('    def reset(self):', '''    def on_train_begin(self, args, state, control, **kwargs):
        assert state.global_step == 450 and state.max_steps == 1000
        assert args.lr_scheduler_type.value == "constant"
        print(os.environ["ABLATION_ARM"] + "_RESUMED", self.rank, state.global_step, state.max_steps, flush=True)

    def reset(self):''')]:
    assert s.count(before)==1
    s = s.replace(before, after)
p.write_text(s)
p = Path('code/scripts/grpo/run_native_small_fast.sh')
s = p.read_text()
assert s.count('399,449 GRPO_SEED') == 1
p.write_text(s.replace('399,449 GRPO_SEED', ','.join(str(i) for i in range(399,1000,50))+' GRPO_SEED'))
PY
mkdir -p "$out"
ln -s "$ck" "$out/checkpoint-450"
sha256sum kall.pt checkpoint-guard.py code/src/grpo/{grpo,observe,fixed_svd}.py code/scripts/grpo/run_native_{small_fast,fixed_study}.sh > resume.sha256
export ACTIVE_PROFILE="$r/kall.pt" ALL_PROFILE="$r/kall.pt"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export GRPO_MAX_STEPS=1000 GRPO_SAVE_STEPS=10 GRPO_SAVE_ONLY_MODEL=false GRPO_RESUME=true GRPO_LR_SCHEDULER=constant
cd "$r/code"
echo "$(date -Is) $2 resume $ck on $CUDA_VISIBLE_DEVICES"
bash scripts/grpo/run_native_small_fast.sh "$r/$2" /cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B "$mode" 16:128
