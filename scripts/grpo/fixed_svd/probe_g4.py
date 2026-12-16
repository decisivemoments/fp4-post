"""Per-linear local gradient errors on a real D-off GRPO backward. No optimizer step."""
import json
import os
from pathlib import Path

if __name__ != "probe_patch":
    import torch


def measure(ref, val):
    # Reduce chunks in FP32, including differences between BF16 operands.
    return sum((a.float() - b.float()).abs().sum()
               for a, b in zip(ref.flatten().split(4194304), val.flatten().split(4194304)))


def backward(fn, name, g, x, w, xq, wq, bias):
    assert bias is None
    g = g.to(torch.bfloat16)
    assert all(t.dtype == g.dtype for t in (x, w, xq, wq))
    flat = lambda t: t.reshape(-1, t.shape[-1])
    dx = g @ w
    dw = flat(g).T @ flat(x)
    idx = int(name.split("layers.")[1].split(".")[0])
    if idx in (0, 13, 27):
        rank = int(os.environ["RANK"])
        q = fn.q_backward_outputgrad
        row = dict(name=name, rank=rank, shape=list(g.shape))
        stats = {}
        def record(key, a, b):
            stats[key] = measure(a, b) / a.numel()
        zero = flat(g).abs().amax(-1) == 0
        stats["zero_fraction"] = zero.float().mean()
        for key, ref in (("dx", dx), ("dw", dw), ("dy", g)):
            row[key + "_n"] = ref.numel()
            stats[key + "_scale"] = ref.abs().mean(dtype=torch.float32)
        for mode in ("saved", "direct", "mean"):
            if mode == "saved":
                h = g
            else:
                # Both paths see the same random numbers for stochastic rounding.
                torch.cuda.manual_seed(17001 + 100 * rank + idx)
                h = (fn._quantize_wgrad_operand(g, q) if mode == "direct"
                     else fn.svd_quant(g, q, rank=64, metis_mode="mean"))
                record(mode + "_dy", g, h)
                stats[mode + "_zero"] = (flat(h).abs().mean(-1, dtype=torch.float32) * zero).mean()
            record(mode + "_dx", dx, h @ wq)
            record(mode + "_dw", dw, flat(h).T @ flat(xq))
            del h
        row.update(zip(stats, torch.stack(list(stats.values())).tolist()))
        with (Path(os.environ["G4_OUT"]) / f"rank-{rank}.jsonl").open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        if rank == 0 and "down_proj" in name:
            print("PROBE", name, row["direct_dw"], row["mean_dw"], flush=True)
    return dx, dw.float(), None, None, None, None, None


class ProbeDone(Exception):
    pass


def probe_step(self, model, inputs, num_items_in_batch=None):
    assert self.is_deepspeed_enabled and self.state.global_step == 0
    model.train()
    inputs = self._prepare_inputs(inputs)
    with self.compute_loss_context_manager():
        loss = self.compute_loss(model, inputs)
    print("PROBE_LOSS", loss.item(), flush=True)
    model.backward(loss)
    torch.distributed.barrier()
    print("PROBE_DONE_NO_STEP", flush=True)
    raise ProbeDone


def prepare(root, train, bit, launcher, replace):
    replace(bit, '        quantized_input: torch.Tensor | None,',
            '        quantized_input: torch.Tensor | None, raw_x, probe_name,')
    replace(bit, '        ctx.save_for_backward(\n            input_,',
            '        ctx.probe_name = probe_name\n        ctx.save_for_backward(\n            raw_x, weight, input_,')
    src = bit.read_text()
    replace(bit, src[src.index("        input_, weight, bias = ctx.saved_tensors"):src.index("class LinearLowbit(torch.nn.Module)")],
            "        from probe_g4 import backward\n        return backward(LinearLowbitFunction, ctx.probe_name, grad_output, *ctx.saved_tensors)\n\n")
    replace(bit, 'native_fixed_amax=None, native_mean_width=0):',
            'native_fixed_amax=None, native_mean_width=0, raw_x=None, probe_name=None):')
    replace(bit, '            quantized_input,\n        )',
            '            quantized_input, raw_x, probe_name,\n        )')
    replace(bit, '                shared_input = self._get_shared_quantized_input(x)',
            '                raw_x = x.to(self.compute_dtype)\n                shared_input = self._get_shared_quantized_input(x)')
    for part in ("vlinear", "warmup_linear"):
        replace(bit, f'self.{part}(x, quantized_input=shared_input)',
                f'self.{part}(x, quantized_input=shared_input, raw_x=raw_x, probe_name=self.layer_name + ".{part}")')
    replace(train, '    trainer_class = GRPOTrainer', '''    from probe_g4 import probe_step, ProbeDone
    class ProbeTrainer(GRPOTrainer):
        training_step = probe_step
    trainer_class = ProbeTrainer''')
    replace(train, '    trainer.train(resume_from_checkpoint=resume_checkpoint)', '''    assert type(trainer) is ProbeTrainer
    try:
        trainer.train(resume_from_checkpoint=resume_checkpoint)
    except ProbeDone:
        return
    raise RuntimeError("missing probe")''')
    replace(launcher, '    CUDA_VISIBLE_DEVICES=0 "$python" -u "$code/scripts/grpo/fixed_svd/ppu_smoke.py" \\\n        "$workspace/Qwen3-0.6B" "$root/kall.pt" > "$root/smoke.log" 2>&1\n    grep -q \'^SMOKE_OK\' "$root/smoke.log"','''    export G4_OUT="$root"
    export PYTHONPATH="$code/scripts/grpo/fixed_svd:$PYTHONPATH"
    grep -q "class ProbeTrainer" "$code/src/grpo/grpo.py"''')
