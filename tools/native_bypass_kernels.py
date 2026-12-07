"""FP32 correction with a fixed order over the protected channels."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rowwise_correction(values, weights, output, elements, cols: tl.constexpr,
                        channels: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    row, col = index // cols, index % cols
    acc = tl.full((block,), 0, tl.float32)
    for k in tl.static_range(channels):
        value = tl.load(values + row * channels + k, index < elements, other=0)
        weight = tl.load(weights + col * channels + k, index < elements, other=0)
        acc = tl.fma(value, weight, acc)
    tl.store(output + index, acc, index < elements)


def rowwise_correction(values, weights):
    rows, channels = values.shape
    cols = weights.shape[0]
    output = torch.empty((rows, cols), dtype=torch.float32, device=values.device)
    elements = rows * cols
    _rowwise_correction[(triton.cdiv(elements, 256),)](values, weights, output, elements, cols, channels, 256)
    return output
