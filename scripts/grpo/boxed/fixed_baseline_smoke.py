"""Tiny real Qwen2/Qwen3 forward, decode and backward, without modifying training."""
import sys
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, Qwen2Config, Qwen3Config
from grpo import MetisArgs, replace_model_with_metis, install_fixed_amax_qdq
from Metis.Metis.bitlinear import BitLinear, LinearLowbitFunction
from Metis.Metis.native_fp4 import condition_fp4_input
from qwen_protocol import align_positions


def smoke(config, hadamard, device, path):
    torch.manual_seed(17)
    model = AutoModelForCausalLM.from_config(config).to(device=device, dtype=torch.bfloat16).eval()
    args = MetisArgs(enable_forward_svd=False, enable_activation_svd=False, enable_backward_svd=False,
                     cache_quantized_weight=True, enable_nv_recipe=hadamard, hadamard_backend="torch_gemm",
                     te_backward_sr=True)
    args.device = device
    replace_model_with_metis(model, args)
    profile = {}
    for name, layer in model.named_modules():
        if name.endswith((".q_proj", ".o_proj", ".gate_proj", ".down_proj")):
            profile[name] = (torch.ones(layer.warmup_linear.in_features), torch.tensor(2.), torch.tensor(.25))
    torch.save(profile, path)
    install_fixed_amax_qdq(model, path)
    model.register_forward_pre_hook(align_positions, with_kwargs=True)
    layers = [m for m in model.modules() if isinstance(m, BitLinear)]
    assert len(layers) == 7 and all(m.qdq_peak.item() == 2 and m.qdq_center.item() == 0 for m in layers)
    assert LinearLowbitFunction.enable_nv_recipe == hadamard
    x = torch.randn(2, 5, 64, device=device, dtype=torch.bfloat16)
    x[0, 0, 0] = 8
    x[:, -1] *= .05
    q = layers[0]
    actual = q._get_shared_quantized_input(x)
    anchor = condition_fp4_input(x.flatten(0, 1), q.qdq_peak)
    expected = LinearLowbitFunction.quantize_input(anchor)[:-1].view_as(x)
    assert torch.equal(actual, expected)
    assert torch.equal(actual[:, -1:], q._get_shared_quantized_input(x[:, -1:]))
    x.requires_grad_()
    q(x).float().sum().backward()
    assert x.grad[0, 0, 0] == 0 and x.grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    ids = torch.tensor([[0, 0, 4, 5, 6], [1, 2, 3, 4, 5]], device=device)
    mask = ids.ne(0).long()
    pos = torch.tensor([[1, 1, 0, 1, 2], [0, 1, 2, 3, 4]], device=device)
    observed = []
    handle = model.register_forward_pre_hook(lambda m, a, kw: observed.append(kw['position_ids'].clone()),
                                             with_kwargs=True)
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    assert torch.equal(observed[0], pos)
    logits.float().square().mean().backward()
    for m in layers:
        grad = m.warmup_linear.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    with torch.no_grad():
        prefix = model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1], use_cache=True)
        inputs = model.prepare_inputs_for_generation(ids, attention_mask=mask, past_key_values=prefix.past_key_values,
                                                     cache_position=torch.tensor([4], device=device), use_cache=True)
        decoded = model(**inputs).logits
        assert torch.equal(observed[-1], pos[:, -1:])
        delta = (decoded[:, -1] - logits[:, -1]).abs().max().item()
        assert delta < .05, delta
    handle.remove()
    profile[next(iter(profile))] = (torch.ones(64), torch.tensor(float('nan')), torch.tensor(1.))
    torch.save(profile, path)
    try:
        install_fixed_amax_qdq(model, path)
    except ValueError as e:
        assert 'Invalid raw amax' in str(e)
    else:
        raise AssertionError("Accepted NaN peak")
    print("PASS", device, config.model_type, "Hadamard" if hadamard else "Direct", "max_logit_delta", delta)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as folder:
        for cls in (Qwen2Config, Qwen3Config):
            for hadamard in (False, True):
                config = cls(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64)
                smoke(config, hadamard, sys.argv[1], Path(folder)/'profile.pt')
    print("SMOKE_OK")
