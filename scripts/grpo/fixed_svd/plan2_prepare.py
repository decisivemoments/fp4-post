"""Apply only to a fresh export of cc438da (1.7B) or 009861d (0.6B)."""
from pathlib import Path
import runpy
import sys

root = Path(sys.argv[1])
arm = sys.argv[2]
assert arm in ("resume200", "B-off", "B-default", "D-off", "D-default")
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

launcher = root/"scripts/grpo/run_ppu_qwen06_grpo.sh"
replace(launcher, "--lr_scheduler_type constant", "--lr_scheduler_type linear")
replace(launcher, "batches=(64 32 16)", "batches=(64)")
if arm.endswith("-off"):
    replace(train, "    trainer = trainer_class(", '''    training_args.chat_template_kwargs = {"enable_thinking": False}
    trainer = trainer_class(''')
replace(train, '        kwargs.setdefault("use_cache", script_args.generation_use_cache)', f'''        if not getattr(model, "_checked_template", False):
            ids = kwargs.get("input_ids", kwargs.get("inputs", args[0] if args else None))
            assert ids is not None and ids.shape[0] == 64
            suffix = "<|im_start|>assistant\\n" + ("<think>\\n\\n</think>\\n\\n" if {arm.endswith("-off")} else "")
            assert all(t.endswith(suffix) for t in trainer.processing_class.batch_decode(ids[:, -16:]))
            print("TEMPLATE_OK {arm}", tuple(ids.shape), flush=True)
            model._checked_template = True
        kwargs.setdefault("use_cache", script_args.generation_use_cache)''')
if arm == "B-default":
    replace(launcher, "--save_steps 100", "--save_steps 10")
if arm in ("B-off", "B-default"):
    # Direct uses the same activation group and STE clamp as the two D branches.
    bit = root/"src/Metis/Metis/bitlinear.py"
    replace(bit, "        mean_width = self.native_moving_mean_width or (16 if self.native_local_mean16 else 0)", """        if self.qdq_peak is not None and not self.is_svd_quant:
            shared_input = self._get_shared_quantized_input(x)
            if torch.is_grad_enabled() and x.requires_grad:
                x = (x.to(self.compute_dtype) - self.qdq_center).clamp(-self.qdq_peak, self.qdq_peak)
            return self.warmup_linear(x, quantized_input=shared_input)
        mean_width = self.native_moving_mean_width or (16 if self.native_local_mean16 else 0)""")
    for path in (train, launcher):
        path.write_text(path.read_text().replace("fixed_all_w_svd_qdq", "fixed_all_direct_qdq"))
    replace(launcher, "--metis_enable_forward_svd true --metis_forward_svd_rank 64\n            --metis_native_fixed_mode fixed_all_direct_qdq",
            "--metis_enable_forward_svd false\n            --metis_native_fixed_mode fixed_all_direct_qdq")
    replace(launcher, "fixed QDQ W-SVD", "fixed QDQ Direct")
    replace(train, 'svd_mode = native_mode == "moving_mean_64_w_svd" or fixed_qdq',
            'svd_mode = native_mode == "moving_mean_64_w_svd"')
    replace(train, "not script_args.metis_native_fp4 and not svd_mode",
            "not script_args.metis_native_fp4 and not (svd_mode or fixed_qdq)")
    src = train.read_text()
    replace(train, src[src.index("        if (not layer.is_svd_quant"):src.index("        key = name.replace", src.index("def install_fixed_qdq_svd"))],
            '''        if layer.is_svd_quant or layer.warmup_linear.native_fp4 or layer.native_moving_mean_width:
            raise ValueError(f"Expected Direct QDQ without moving mean: {name}")
''')
    replace(train, "Fixed QDQ W-SVD rank=64", "Fixed QDQ Direct")
    replace(smoke, "enable_forward_svd=True", "enable_forward_svd=False")
    src = smoke.read_text()
    replace(smoke, src[src.index("        v = layer.vlinear"):src.index("        if w.bias")],
            """        w = layer.warmup_linear
        expected = fixed @ w._get_quantized_weight(w.weight).T
""")
    replace(smoke, '("s", "ulinear.weight", "vlinear.weight", "warmup_linear.weight")', '("warmup_linear.weight",)')
    replace(smoke, "two-branch output", "Direct output")
