"""A/B fixed-scale and anchored QDQ in single-token decode graphs on one device."""
import statistics
import sys
import time
from types import SimpleNamespace

import torch

from check_fixed_scale import BitLinear, Fn, Q, activation, identical


def capture(layer, x):
    for _ in range(3):
        activation(layer, x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = activation(layer, x)
    return graph, y


def measure(graph):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(100):
        graph.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1e4  # microseconds per replay


def run(path):
    widths = set()
    for mean, _, peak in torch.load(path, map_location="cpu", weights_only=True).values():
        if mean.numel() in widths:
            continue
        widths.add(mean.numel())
        center = mean.cuda().bfloat16()
        bound = peak.to(center).reshape(())
        layer = SimpleNamespace(qdq_center=center, qdq_peak=bound,
                                compute_dtype=center.dtype, qdq_scalar_unit=None)
        x = center.expand(64, 1, -1).clone()
        ref, a = capture(layer, x)
        BitLinear.cache_fixed_qdq_scale(layer)
        fast, b = capture(layer, x)
        for scale in (0, 0.01, 0.1, 1, 2):
            x.copy_(center + torch.randn_like(x) * (scale * bound))
            ref.replay()
            fast.replay()
            identical(a, b)
        times = {ref: [], fast: []}
        for i in range(10):
            for graph in ((ref, fast) if i % 2 == 0 else (fast, ref)):
                times[graph].append(measure(graph))
        print("PASS", mean.numel(), "median_us", *(round(statistics.median(v), 2) for v in times.values()),
              "cached_faster", sum(t < u for t, u in zip(times[fast], times[ref])), "/10", flush=True)


if __name__ == "__main__":
    Fn.q_forward_input = Q
    Fn.compute_dtype = torch.bfloat16
    torch.manual_seed(42)
    with torch.cuda.stream(torch.cuda.Stream()):
        for path in sys.argv[1:]:
            run(path)
