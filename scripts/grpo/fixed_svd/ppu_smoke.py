"""Exercise the frozen PPU D arm on the actual Qwen weights before launching GRPO."""
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from grpo import MetisArgs, replace_model_with_metis, install_fixed_qdq_svd
from Metis.Metis.bitlinear import BitLinear, LinearLowbitFunction
from rollout_cuda_graph import generate_with_cuda_graph


def main(model_path, calibration):
    torch.manual_seed(42)
    print("Loading original weights and splitting projections", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    args = MetisArgs(enable_forward_svd=True, forward_svd_rank=64,
                     enable_activation_svd=False, enable_backward_svd=False, cache_quantized_weight=True)
    model = replace_model_with_metis(model, args).to(device="cuda", dtype=torch.bfloat16)
    install_fixed_qdq_svd(model, Path(calibration))
    layers = [m for m in model.modules() if isinstance(m, BitLinear)]
    layer = layers[0]
    mu, peak = layer.qdq_center, layer.qdq_peak
    x = (torch.randn(2, 16, mu.numel(), device="cuda") * 0.05 * peak).bfloat16() + mu
    # Compare a small batch to an independent peak-setting row, then force clipping.
    ref = LinearLowbitFunction.quantize_input
    anchor = torch.ones_like(x[:1]) * peak
    expected = ref(torch.cat([x - mu, anchor]))[:2] + mu
    torch.testing.assert_close(layer._get_shared_quantized_input(x), expected, rtol=0, atol=0)
    x = x.clone()
    x[0, 0, :2] = mu[:2] + peak * torch.tensor([2., -2.], device="cuda")
    x.requires_grad_()
    residual = (x.detach() - mu).clamp(-peak, peak)
    fixed = ref(residual) + mu
    with torch.no_grad():
        v = layer.vlinear
        w = layer.warmup_linear
        low = layer.ulinear(layer.s * (fixed @ v._get_quantized_weight(v.weight).T))
        expected = low + (fixed @ w._get_quantized_weight(w.weight).T)
        if w.bias is not None:
            expected += w.bias
    actual = layer(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.float().square().mean().backward()
    assert x.grad.isfinite().all() and x.grad[0, 0, :2].count_nonzero() == 0 and x.grad.norm() > 0
    model.zero_grad(set_to_none=True)
    print("PASS fixed peak, clamp gradients and two-branch output", flush=True)

    ids = torch.randint(10, 10000, (2, 16), device="cuda")
    model.eval()
    stats = {"replays": 0}
    with torch.no_grad():
        out = generate_with_cuda_graph(
            model, model.generate, input_ids=ids, attention_mask=torch.ones_like(ids),
            graph_stats=stats, do_sample=False, min_new_tokens=5, max_new_tokens=5, use_cache=True,
        )
    assert stats["replays"] >= 4 and out.shape == (2, 21)
    print("PASS graph", stats, flush=True)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids, use_cache=False).loss
    assert torch.isfinite(loss)
    loss.backward()
    for name in ("s", "ulinear.weight", "vlinear.weight", "warmup_linear.weight"):
        norms = torch.stack([m.get_parameter(name).grad.float().norm() for m in layers])
        assert torch.isfinite(norms).all() and norms.min() > 0, name
        print("PASS", name, len(norms), norms.min().item(), norms.max().item(), flush=True)
    print("SMOKE_OK", loss.item(), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
