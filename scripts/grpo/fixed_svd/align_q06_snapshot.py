"""Patch a fresh export of the test D snapshot, never the live training tree."""
from pathlib import Path
import sys

root = Path(sys.argv[1])
train = root / "src/grpo/grpo.py"
smoke = root / "scripts/grpo/fixed_svd/ppu_smoke.py"
hook = root / "src/grpo/q06_positions.py"
assert not hook.exists()
hook.write_text('''import torch


def align_positions(module, args, kwargs):
    if kwargs.get("past_key_values") is not None or kwargs.get("position_ids") is not None:
        return
    mask = kwargs.get("attention_mask")
    if mask is None or mask.ndim != 2:
        return
    pos = (mask.long().cumsum(-1) - 1).masked_fill(mask.eq(0), 1)
    kwargs["position_ids"] = pos
    if not getattr(module, "_logged_positions", False):
        print("Q06_ALIGNED", tuple(pos.shape), "left_pad_rows", int(mask[:, 0].eq(0).sum()), flush=True)
        module._logged_positions = True
''')


def replace_once(path, before, after):
    text = path.read_text()
    assert text.count(before) == 1, before
    path.write_text(text.replace(before, after))


line = "            install_fixed_qdq_svd(model, script_args.metis_native_calibration)"
replace_once(train, line, line + '''
            from q06_positions import align_positions
            model.register_forward_pre_hook(align_positions, with_kwargs=True)''')
replace_once(smoke, '    model.eval()', '''    model.eval()
    from q06_positions import align_positions
    mask = torch.ones_like(ids)
    mask[0, :7] = 0
    expected_pos = (mask.cumsum(-1) - 1).masked_fill(mask.eq(0), 1)
    observed = []
    def record(module, args, kwargs):
        observed.append(kwargs["position_ids"].detach().clone())
    model.register_forward_pre_hook(align_positions, with_kwargs=True)
    handle = model.register_forward_pre_hook(record, with_kwargs=True)''')
replace_once(smoke, 'attention_mask=torch.ones_like(ids),\n', 'attention_mask=mask,\n')
replace_once(smoke, '    assert torch.isfinite(loss)', '''    handle.remove()
    assert torch.equal(observed[0], expected_pos)
    assert torch.equal(observed[-1], expected_pos)
    assert len(observed) == 6
    for i, pos in enumerate(observed[1:-1], 1):
        assert torch.equal(pos, expected_pos[:, -1:] + i)
    print("PASS left padding, prefill, four decode positions and train", flush=True)
    assert torch.isfinite(loss)''')
replace_once(smoke, 'attention_mask=torch.ones_like(ids), labels=ids', 'attention_mask=mask, labels=ids')
