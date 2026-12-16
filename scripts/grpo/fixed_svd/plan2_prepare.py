"""Apply only to a fresh export of cc438da (1.7B) or 009861d (0.6B)."""
from pathlib import Path
import runpy
import sys

root = Path(sys.argv[1])
arm = sys.argv[2]
assert arm == "resume200"
patch = runpy.run_path(str(Path(__file__).with_name("align_q06_snapshot.py")))
replace = patch["replace_once"]
train, smoke, hook = (patch[k] for k in ("train", "smoke", "hook"))
replace(hook, "Q06_ALIGNED", "POSITION_ALIGNED")
replace(train, "        seen.add(key)\n    if len(targets) != 196", """        assert torch.equal(layer.qdq_center.cpu(), mean)
        assert torch.equal(layer.qdq_peak.cpu(), peak.reshape(()))
        seen.add(key)
    if len(targets) != 196""")
if arm == "resume200":
    # The original 1.7B hook has the same formula. Keep a single copy for smoke and train.
    src = train.read_text()
    replace(train, src[src.index("        def relative_positions("):src.index("    trainer = trainer_class(")], "")
    replace(train, "    trainer_class = GRPOTrainer", '''    class Resume200(GRPOTrainer):
        def _load_optimizer_and_scheduler(self, checkpoint):
            # ZeRO restored the optimizer. Rebuild this constant LambdaLR from
            # verified plain scalar metadata, without deserializing scheduler.pt.
            path = Path(checkpoint)
            assert self.is_deepspeed_enabled and path.name == "checkpoint-200"
            assert sha256((path/"scheduler.pt").read_bytes()).hexdigest() == "69a75cc793946bd62fa5b9698ed6bf31d420fd052ff6e56ccd47d71bebbb291d"
            assert self.args.lr_scheduler_type.value == "constant" and self.args.learning_rate == 1e-6
            lr = [1e-6, 1e-6]
            state = dict(base_lrs=lr, last_epoch=200, verbose=False, _step_count=201,
                         _get_lr_called_within_step=False, _last_lr=list(lr), lr_lambdas=[None, None])
            assert self.lr_scheduler.state_dict()["base_lrs"] == lr
            self.lr_scheduler.load_state_dict(dict(state))
            assert self.lr_scheduler.state_dict() == state
            assert [g["lr"] for g in self.optimizer.param_groups] == lr
            print("RESUME_CONSTANT_OK", self.lr_scheduler.state_dict(), flush=True)
    trainer_class = Resume200''')
    launcher = root / "scripts/grpo/fixed_svd/run_q17.sh"
    replace(launcher, "code=$root/code", 'code=$(realpath "$(dirname "$0")/../../..")')
    replace(launcher, '    warm=$(realpath "$warm")', '''    warm=$(realpath "$warm")
    test -s "$root/diagnostics.done"
    cmp "$warm/kall.pt" "$root/kall.pt"
    cmp "$warm/inputs.sha256" "$root/inputs.sha256"
    wait_idle
    log "resume aligned smoke"
    CUDA_VISIBLE_DEVICES=0 "$python" -u "$p/ppu_smoke.py" "$base" "$root/kall.pt" > "$code/resume-smoke.log" 2>&1
    grep -q '^SMOKE_OK' "$code/resume-smoke.log"''')
    replace(launcher, ' > "$out/command.sh"', ' > "$out/$tag.command.sh"')
    replace(launcher, ' >> "$out/command.sh"', ' >> "$out/$tag.command.sh"')
    replace(launcher, '        cp "$out/command.sh" "$out/$tag.command.sh"', '        export Q17_LAUNCH="$out/$tag.command.sh"')
    replace(root/"src/grpo/q17_checkpoint.py", "import json", "import json\nimport os")
    replace(root/"src/grpo/q17_checkpoint.py", "path.parent.parent/'command.sh'", "os.environ['Q17_LAUNCH']")
    sys.exit()
