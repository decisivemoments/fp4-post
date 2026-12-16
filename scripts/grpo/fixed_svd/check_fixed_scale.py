"""Compare the two fixed activation paths on supplied kall.pt files, outside training."""
import argparse
from types import SimpleNamespace

import torch

from Metis.Metis.bitlinear import BitLinear, LinearLowbitFunction as Fn
from Metis.Metis.quant import Cast2NVFp4e2m1BlockNOSR as Q, Cast2NVFp4e2m1Block as G


def identical(a, b):
    assert torch.isfinite(a).all() and torch.equal(a.contiguous().view(torch.uint8),
                                                   b.contiguous().view(torch.uint8))


def activation(layer, x):
    return BitLinear._quantize_shared_activation(layer, x, None, "probe")


def linear(layer, x, weight):
    shared = activation(layer, x)
    clipped = (x - layer.qdq_center).clamp(-layer.qdq_peak, layer.qdq_peak)
    y = Fn.apply(clipped, weight, None, Q.quantize_dequantize(weight), shared)
    torch.manual_seed(17)  # Identical stochastic rounding in both G4 backwards.
    return (y, *torch.autograd.grad(y, (x, weight), torch.ones_like(y)))


def check(path, device):
    profiles = torch.load(path, map_location="cpu", weights_only=True)
    count = 0
    widths = set()
    for mean, _, peak in profiles.values():
        center = mean.to(device=device, dtype=torch.bfloat16)
        bound = peak.to(center).reshape(())
        layer = SimpleNamespace(qdq_center=center, qdq_peak=bound,
                                compute_dtype=center.dtype, qdq_scalar_unit=None)
        width = center.numel()
        for shape in [(64, 1, width), (2, 17, width)]:
            x = center + torch.randn(shape, device=device, dtype=center.dtype) * (bound / 5)
            x[0, 0, :16] = center[:16]
            x[1, 0, :2] = center[:2] + bound * x.new_tensor([-2, 2])
            layer.qdq_scalar_unit = None
            orig = activation(layer, x)
            BitLinear.cache_fixed_qdq_scale(layer)
            identical(orig, activation(layer, x))
            count += x.numel()
        if width not in widths:
            widths.add(width)
            x = x.requires_grad_()
            w = torch.randn(64, width, dtype=x.dtype, device=device, requires_grad=True)
            fast = linear(layer, x, w)
            layer.qdq_scalar_unit = None
            ref = linear(layer, x, w)
            for a, b in zip(ref, fast):
                identical(a, b)
    print("PASS", path, len(profiles), count, "activation values; G4 linear widths", sorted(widths), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.manual_seed(42)
    Fn.q_forward_input = Q
    Fn.q_backward_outputgrad = G
    Fn.compute_dtype = torch.bfloat16
    for path in args.paths:
        check(path, args.device)
