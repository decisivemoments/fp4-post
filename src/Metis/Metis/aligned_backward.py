"""Aligned QDQ counterpart of NativeFP4LinearFunction for fixed-mean direct backward."""
import torch
from torch.nn import functional as F
from .quant import NVFP4BackwardSR as SR


def operand(x, stochastic, decode=False):
    width = x.shape[-1]
    if width % 16:
        x = F.pad(x, (0, -width % 16))
    state = SR.get_scalar(x)
    scale, inv, amax = state
    if stochastic:
        codes = SR.quant(x, state).float()
    else:
        b = x.float().reshape(-1, 16)
        z = b.abs() * (scale * inv).clamp_min(1e-30).reciprocal()
        mag = ((z > .25).float() + (z >= .75) + (z > 1.25) + (z >= 1.75)) * .5
        mag = mag + (z > 2.5) + (z >= 3.5) + (z > 5) * 2
        codes = mag.copysign(b).view_as(x)
    u = (codes.reshape(-1, 16) * scale).bfloat16().view_as(x)
    decoded = SR.rquant(codes, state)[:, :width] if decode else None
    return u, amax / 2688, decoded


def multiply(left, right, mean=None):
    a, ga, decoded = left
    b, gb, _ = right
    # Native rounds the unscaled product first, then adds the correction in FP32.
    y = (a @ b.T).float() * (ga * gb)
    if mean is not None:
        y = y + decoded.sum(-1, keepdim=True) * mean.float().reshape(1, -1)
    return y.bfloat16()


class TransposeCache:
    def __init__(self):
        self.task = None
        self.value = None

    def pack(self, residual):
        task = torch._C._current_graph_task_id()
        if task < 0:
            return operand(residual.T, True)
        if task != self.task:
            self.value = operand(residual.T, True)
            self.task = task
        return self.value


def gradients(g, residual, weight, mean, cache, need_x=True, need_w=True):
    dx = dw = None
    if need_x:
        dx = multiply(operand(g, True), operand(weight.T, False))
    if need_w:
        xt = cache.pack(residual)
        dw = multiply(operand(g.T, True, decode=True), xt, mean)
    return dx, dw


class AlignedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, xq, wq, mean, peak, cache):
        ctx.save_for_backward(x, weight, mean, peak)
        ctx.cache = cache
        if isinstance(wq, tuple):
            u, scale, correction = wq
            product = xq @ u.T
            main = (product.float() * ((peak.float() / 2688) * scale)).bfloat16()
            out = (main.float() + correction).bfloat16()
        else:
            out = xq @ wq.T
        return out if bias is None else out + bias

    @staticmethod
    def backward(ctx, grad):
        x, w, mean, peak = ctx.saved_tensors
        residual = x.reshape(-1, x.shape[-1]) - mean
        g = grad.reshape(-1, grad.shape[-1]).bfloat16()
        dx, dw = gradients(g, residual.clamp(-peak, peak), w, mean, ctx.cache,
                           *ctx.needs_input_grad[:2])
        if dx is not None:
            dx = (dx * (residual.abs() <= peak)).view_as(x)
        db = g.sum(0) if ctx.needs_input_grad[2] else None
        return dx, dw, db, None, None, None, None, None
