"""Packed NVFP4 GEMM for Metis linear layers."""

import os
from functools import lru_cache

import torch
import torch.nn.functional as F


# The TE backend uses the optional Transformer Engine 2.19+ PyTorch extension.
_QUANTIZER_BACKEND = os.environ.get("METIS_NATIVE_FP4_QUANTIZER", "torch")


def _align(size, multiple):
    return (size + multiple - 1) // multiple * multiple


def _pack(value, stochastic, *, decode=False):
    rows, cols = value.shape
    blocks = value.float().contiguous().reshape(rows, cols // 16, 16)
    scale = blocks.abs().amax(dim=-1) / 6
    global_scale = (scale.amax() / 448).clamp_min(torch.finfo(torch.float32).tiny)
    fp8_scale = (scale / global_scale).to(torch.float8_e4m3fn)
    # Encode against the unrounded block scale, as in the simulation.
    nonzero_scale = torch.where(scale == 0, 1.0, scale)
    magnitude = (blocks.abs() / nonzero_scale.unsqueeze(-1)).clamp_max(6)
    levels = value.new_tensor([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
    upper = torch.bucketize(magnitude, levels[1:-1]) + 1
    lower = upper - 1
    lo, hi = levels[lower], levels[upper]
    fraction = (magnitude - lo) / (hi - lo)
    if stochastic:
        round_up = torch.rand_like(fraction) < fraction
    else:
        round_up = (fraction > .5) | ((fraction == .5) & ((lower & 1) != 0))
    indices = torch.where(round_up, upper, lower)
    codes = indices | ((blocks < 0).long() << 3)
    codes = codes.to(torch.uint8).view(rows, cols // 2, 2)
    packed = (codes[..., 0] | (codes[..., 1] << 4)).view(torch.float4_e2m1fn_x2)

    scales = _swizzle_scales(fp8_scale.view(torch.uint8), rows, cols)
    if decode:
        decoded = (levels[indices].copysign(blocks)
                   * (fp8_scale.float() * global_scale).unsqueeze(-1))
        return packed, scales, global_scale, decoded.reshape(rows, cols)
    return packed, scales, global_scale


def _swizzle_scales(scales, rows, cols):
    # cuBLASLt stores each group of 128 rows by 4 scales in 32x16 order.
    scale_rows = _align(rows, 128)
    if scales.shape[0] != scale_rows:
        scales = F.pad(scales, (0, 0, 0, scale_rows - scales.shape[0]))
    scales = scales.reshape(-1, 4, 32, cols // 64, 4)
    return scales.permute(0, 3, 2, 1, 4).contiguous().flatten().view(torch.float8_e4m3fn)


@lru_cache(maxsize=None)
def _te_quantizer(device, stochastic):
    from importlib.metadata import version
    from packaging.version import Version
    from transformer_engine.pytorch import NVFP4Quantizer

    if Version(version("transformer-engine")) < Version("2.19"):
        raise RuntimeError("The TE NVFP4 backend requires Transformer Engine 2.19 or newer.")
    with torch.cuda.device(device):
        quantizer = NVFP4Quantizer(
            rowwise=True, columnwise=False, with_rht=False,
            with_2d_quantization=False, stochastic_rounding=stochastic,
            with_random_sign_mask=False,
        )
        quantizer.optimize_for_gemm = False  # Swizzle explicitly for torch._scaled_mm.
        return quantizer


def _pack_te(value, stochastic, *, decode):
    rows, cols = value.shape
    quantizer = _te_quantizer(value.device, stochastic)
    quantized = quantizer(value.contiguous())
    packed = quantized._rowwise_data.view(torch.float4_e2m1fn_x2)
    scales = _swizzle_scales(quantized._rowwise_scale_inv.view(torch.uint8), rows, cols)
    global_scale = quantized._amax_rowwise.reshape(()) / (6 * 448)
    if decode:
        return packed, scales, global_scale, quantized.dequantize(dtype=torch.float32)
    return packed, scales, global_scale


def _offset_product(offset, other):
    if offset.shape[-1] == 1:
        row_sums = other if other.ndim == 1 else other.sum(dim=-1)
        return offset * row_sums
    return offset @ other.t()


def pack_fp4_operand(value, *, stochastic=False, decode=False):
    rows, cols = value.shape
    padding = (0, _align(cols, 64) - cols, 0, _align(rows, 16) - rows)
    if any(padding):
        value = F.pad(value, padding)
    if _QUANTIZER_BACKEND == "te":
        return _pack_te(value, stochastic, decode=decode)
    if _QUANTIZER_BACKEND != "torch":
        raise ValueError(f"Unknown METIS_NATIVE_FP4_QUANTIZER: {_QUANTIZER_BACKEND}")
    return _pack(value, stochastic, decode=decode)


def condition_fp4_input(residual, amax):
    """Clamp to a calibrated amax and force that amax via one disposable row."""
    clipped = torch.minimum(torch.maximum(residual, -amax), amax)
    anchor = F.pad(amax.reshape(1, 1), (0, residual.shape[1] - 1))
    return torch.cat((clipped, anchor), dim=0)


def sparse_channel_mean(flat, width):
    mean = flat.float().mean(0).to(flat.dtype)
    return select_mean_channels(mean, width)


def select_mean_channels(mean, width):
    channels = mean.abs().topk(width).indices
    return torch.zeros_like(mean).scatter_(0, channels, mean[channels])


def decode_fp4_columns(operand, channels, rows):
    """Decode only the selected input columns of a packed NVFP4 weight."""
    packed, scales, global_scale = operand[:3]
    codes = packed.view(torch.uint8)[:rows].index_select(1, channels // 2)
    codes = (codes >> (4 * (channels % 2))).bitwise_and(15)
    magnitude = codes.bitwise_and(7).float()
    magnitude = torch.where(magnitude < 4, magnitude * 0.5,
                            torch.where(magnitude < 6, magnitude - 2, 2 * (magnitude - 4)))
    signed = torch.where(codes < 8, magnitude, -magnitude)
    row = torch.arange(rows, device=channels.device).unsqueeze(1)
    block = channels // 16
    # Invert the cuBLASLt scale swizzle for just these row and block indices.
    scale_index = ((((row // 128) * (packed.shape[1] // 32) + block // 4) * 32 + row % 32)
                    * 4 + (row // 32) % 4) * 4 + block % 4
    selected_scales = scales.view(torch.uint8)[scale_index].view(torch.float8_e4m3fn).float()
    return (signed * selected_scales) * global_scale


def fp4_mm(
    left, right, *, left_sr=False, right_sr=False, left_offset=None,
    right_offset=None, packed_left=None, packed_right=None,
):
    """Multiply two row-major matrices, transposing the second after packing."""
    rows, reduction = left.shape
    cols = right.shape[0]
    if packed_left is None:
        packed_left = pack_fp4_operand(
            left, stochastic=left_sr, decode=right_offset is not None,
        )
    a, scale_a, global_a, *decoded_a = packed_left
    if packed_right is None:
        packed_right = pack_fp4_operand(
            right, stochastic=right_sr, decode=left_offset is not None,
        )
    b, scale_b, global_b, *decoded_b = packed_right
    result = torch._scaled_mm(a, b.t(), scale_a, scale_b, out_dtype=torch.bfloat16)
    result = result[:rows, :cols].float() * (global_a * global_b)

    # Compute the low-rank mean terms with the same quantized residuals used by GEMM.
    if left_offset is not None:
        decoded = decoded_b[0][:cols]
        if decoded.ndim == 2:
            decoded = decoded[:, :reduction]
        result = result + _offset_product(left_offset.float(), decoded)
    if right_offset is not None:
        result = result + _offset_product(right_offset.float(), decoded_a[0][:rows, :reduction]).t()
        if left_offset is not None:
            if left_offset.shape[-1] == right_offset.shape[-1] == 1:
                result = result + reduction * left_offset.float() * right_offset.float().t()
            else:
                result = result + _offset_product(left_offset.float(), right_offset.float().expand(cols, reduction))
    return result.to(left.dtype)


def fp4_linear(flat, weight, bias, output_shape, *, mean=None, packed_input=None, packed_weight=None,
               fixed_correction=None):
    output = fp4_mm(flat, weight, left_offset=mean, packed_left=packed_input, packed_right=packed_weight)
    if fixed_correction is not None:
        # Match the calibrated replay: round the main projection before adding the correction.
        output = (output.float() + fixed_correction).to(flat.dtype)
    if bias is not None:
        output = output + bias
    return output.reshape(*output_shape, weight.shape[0])


class WgradInputCache:
    """Reuse the sampled X-transpose operand within one autograd traversal."""

    def __init__(self):
        self.entry = None

    def pack(self, activation_transpose, *, for_mean=False):
        task = torch._C._current_graph_task_id()
        cached = self.entry
        key = (task, for_mean)
        if task >= 0 and cached is not None and cached[0] == key:
            return cached[1]

        packed = pack_fp4_operand(activation_transpose, stochastic=True, decode=for_mean)
        if for_mean:
            data, scales, global_scale, decoded = packed
            # The gradient mean is uniform over the token dimension.
            row_sums = decoded[:, :activation_transpose.shape[-1]].sum(dim=-1)
            packed = (data, scales, global_scale, row_sums)
        if task >= 0:
            self.entry = (key, packed)
        return packed


class NativeFP4LinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, activation, weight, bias, activation_mean, center_grad, shared_input,
        packed_weight=None, bf16_backward=False, fixed_amax=None, fixed_correction=None,
    ):
        flat = activation.flatten(0, -2) if activation.ndim > 1 else activation.unsqueeze(0)
        packed_input = None
        ctx.wgrad_input_cache = None
        if shared_input is not None:
            flat, packed_input, ctx.wgrad_input_cache = shared_input
        elif activation_mean is not None:
            flat = flat - activation_mean
        ctx.save_for_backward(flat, weight, activation_mean, activation if fixed_amax is not None else None,
                              fixed_amax)
        ctx.center_grad = center_grad
        ctx.bf16_backward = bf16_backward
        ctx.input_shape = activation.shape
        ctx.has_bias = bias is not None
        return fp4_linear(
            flat, weight, bias, activation.shape[:-1],
            mean=activation_mean if fixed_amax is None and fixed_correction is None else None,
            packed_input=packed_input, packed_weight=packed_weight, fixed_correction=fixed_correction,
        )

    @staticmethod
    def backward(ctx, grad_output):
        activation, weight, activation_mean, unclipped, fixed_amax = ctx.saved_tensors
        grad = grad_output.reshape(-1, weight.shape[0])
        grad_input = grad_weight = grad_bias = None
        if fixed_amax is not None and ctx.needs_input_grad[0]:
            residual = unclipped.reshape_as(activation)
            if activation_mean is not None:
                residual = residual - activation_mean
            in_range = residual.abs().le(fixed_amax)
        else:
            in_range = None
        if ctx.bf16_backward:
            grad = grad.to(torch.bfloat16)
            if ctx.needs_input_grad[0]:
                grad_input = (grad @ weight.to(torch.bfloat16)).reshape(ctx.input_shape)
            if ctx.needs_input_grad[1]:
                operand = activation if activation_mean is None else activation + activation_mean
                grad_weight = grad.t() @ operand.to(torch.bfloat16)
            if ctx.has_bias and ctx.needs_input_grad[2]:
                grad_bias = grad.sum(dim=0)
            if in_range is not None:
                grad_input = grad_input * in_range.reshape(ctx.input_shape)
            return (grad_input, grad_weight, grad_bias) + (None,) * (len(ctx.needs_input_grad) - 3)

        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_bias = grad.sum(dim=0)
        grad_mean = grad.mean(dim=0, keepdim=True) if ctx.center_grad else None
        if grad_mean is not None:
            grad = grad - grad_mean
        if ctx.needs_input_grad[0]:
            grad_input = fp4_mm(
                grad, weight.t(), left_sr=True, left_offset=grad_mean,
            ).reshape(ctx.input_shape)
            if in_range is not None:
                grad_input = grad_input * in_range.reshape(ctx.input_shape)
        if ctx.needs_input_grad[1]:
            activation_transpose = activation.t()
            packed_activation = None
            if ctx.wgrad_input_cache is not None:
                packed_activation = ctx.wgrad_input_cache.pack(
                    activation_transpose, for_mean=grad_mean is not None,
                )
            grad_weight = fp4_mm(
                grad.t(), activation_transpose, left_sr=True, right_sr=True,
                packed_right=packed_activation,
                left_offset=grad_mean.t() if grad_mean is not None else None,
                right_offset=activation_mean.reshape(-1, 1) if activation_mean is not None else None,
            )
        return (grad_input, grad_weight, grad_bias) + (None,) * (len(ctx.needs_input_grad) - 3)
