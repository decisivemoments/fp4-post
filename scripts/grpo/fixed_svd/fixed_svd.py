"""Fixed W-SVD calibration and mask-relative positions for the archived Qwen training code."""
from hashlib import sha256
from pathlib import Path

import torch


def install(model, linear, recipe, profile_path, *, width=64, svd=True):
    if recipe not in ('amax', f'mean{width}'):
        raise ValueError(recipe)
    profile = torch.load(profile_path, map_location='cpu', weights_only=True)
    used = set()
    n = 0
    for name, layer in model.named_modules():
        if not isinstance(layer, linear):
            continue
        assert layer.is_svd_quant == svd and layer.warmup_linear.native_fp4
        if svd:
            assert layer.vlinear.native_fp4 and layer.s.numel() == 64
        key = name.replace('.k_proj', '.q_proj').replace('.v_proj', '.q_proj').replace('.up_proj', '.gate_proj')
        mean, raw, centered = profile[key]
        assert mean.shape == (layer.warmup_linear.in_features,) and (width == 'all' or (mean != 0).sum() == width)
        peak = centered if recipe != 'amax' else raw
        assert torch.isfinite(mean).all() and torch.isfinite(peak) and peak > 0
        weight = layer.warmup_linear.weight
        layer.native_fixed_amax = peak.to(device=weight.device, dtype=layer.compute_dtype)
        layer.native_fixed_mean = mean.to(device=weight.device, dtype=layer.compute_dtype) if recipe != 'amax' else None
        layer.native_moving_mean_width = 0
        used.add(key)
        n += 1
    assert n == 196 and used == set(profile) and len(used) == 112
    print(f'Fixed svd={svd} recipe={recipe} projections={n} groups={len(used)} '
          f'profile_sha256={sha256(Path(profile_path).read_bytes()).hexdigest()}', flush=True)

    def align_positions(module, args, kwargs):
        if kwargs.get("past_key_values") is not None or linear.rollout_mean_phase is not None:
            return
        ids = kwargs.get('input_ids')
        mask = kwargs.get('attention_mask')
        if ids is None or mask is None or mask.ndim != 2 or mask.shape != ids.shape:
            raise RuntimeError('Expected complete training sequences with a 2D attention mask')
        kwargs['position_ids'] = (mask.long().cumsum(-1)-1).masked_fill(mask.eq(0), 1)
        if torch.is_grad_enabled() and not getattr(module, '_printed_alignment', False):
            print(f'Fixed SVD aligned training position_ids, input={tuple(ids.shape)}', flush=True)
            module._printed_alignment = True

    return model.register_forward_pre_hook(align_positions, with_kwargs=True)
