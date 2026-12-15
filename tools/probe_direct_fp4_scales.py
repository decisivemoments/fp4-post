"""Separate Direct NVFP4 operand quantization from GEMM on fixed GRPO inputs."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open

from probe_grpo_platform_precision import digest, load_model, score_trajectory
from Metis.Metis.bitlinear import LinearLowbit, LinearLowbitFunction
from Metis.Metis.native_fp4 import fp4_mm, pack_fp4_operand
from Metis.Metis.quant import Cast2NVFp4e2m1BlockNOSR


LAYERS = ("model.layers.0.self_attn.q_proj", "model.layers.12.mlp.down_proj")


def compare(value, reference):
    value = value.float()
    reference = reference.float()
    delta = value - reference
    return {
        "relative_l2": (delta.norm() / reference.norm().clamp_min(1e-30)).item(),
        "mae": delta.abs().mean().item(),
        "max_abs": delta.abs().max().item(),
        "fraction_different": (value != reference).float().mean().item(),
    }


def encode(values, scale):
    nonzero_scale = torch.where(scale == 0, 1.0, scale)
    magnitude = (values.abs() / nonzero_scale.unsqueeze(-1)).clamp_max(6.0)
    levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=values.device)
    upper = torch.bucketize(magnitude.contiguous(), levels[1:-1]) + 1
    lower = upper - 1
    fraction = (magnitude - levels[lower]) / (levels[upper] - levels[lower])
    round_up = (fraction > .5) | ((fraction == .5) & ((lower & 1) != 0))
    code = torch.where(round_up, upper, lower)
    return code, levels[code].copysign(values)


def get_scales(blocks):
    ideal = blocks.abs().amax(dim=-1) / 6
    global_scale = (ideal.amax() / 448).clamp_min(torch.finfo(torch.float32).tiny)
    encoded = (ideal / global_scale).to(torch.float8_e4m3fn).float()
    return ideal, encoded * global_scale


class RoundedScaleQDQ:
    @staticmethod
    def quantize_dequantize(value):
        blocks = value.float().reshape(-1, value.shape[-1] // 16, 16)
        _, effective = get_scales(blocks)
        _, code = encode(blocks, effective)
        return (code * effective.unsqueeze(-1)).reshape_as(value).to(value.dtype)


class FloatScaleQDQ:
    @staticmethod
    def quantize_dequantize(value):
        return Cast2NVFp4e2m1BlockNOSR.quantize_dequantize(value.float()).to(value.dtype)


class TENativeDequantQDQ:
    @staticmethod
    def quantize_dequantize(value):
        rows, cols = value.reshape(-1, value.shape[-1]).shape
        *_, decoded = pack_fp4_operand(value.reshape(rows, cols), decode=True)
        return decoded[:rows, :cols].reshape_as(value).to(value.dtype)


def normalized_te_reference(layer, value, **kwargs):
    # Match where native fp4_mm rounds to BF16 and applies the tensor scales.
    flat = value.reshape(-1, value.shape[-1])
    _, _, scale_x, decoded_x = pack_fp4_operand(flat, decode=True)
    if not hasattr(layer, "_scale_audit_te_weight"):
        _, _, scale_w, decoded_w = pack_fp4_operand(layer.weight, decode=True)
        layer._scale_audit_te_weight = (
            decoded_w[:layer.weight.shape[0], :flat.shape[1]] / scale_w, scale_w,
        )
    weight, scale_w = layer._scale_audit_te_weight
    normalized = decoded_x[:flat.shape[0], :flat.shape[1]] / scale_x
    result = (normalized @ weight.T).bfloat16().float() * (scale_x * scale_w)
    if layer.bias is not None:
        result = result + layer.bias
    return result.to(value.dtype).reshape(*value.shape[:-1], weight.shape[0])


def unpack_native(pack, value):
    rows, cols = value.shape
    data, swizzled, global_scale, decoded = pack
    data = data.view(torch.uint8)[:rows, :cols // 2]
    codes = torch.stack((data.bitwise_and(15), data >> 4), dim=-1).reshape(rows, cols // 16, 16)
    scale = (swizzled.reshape(-1, cols // 64, 32, 4, 4)
             .permute(0, 3, 2, 1, 4).reshape(-1, cols // 16).float()[:rows])
    return codes.bitwise_and(7), scale * global_scale, decoded[:rows, :cols]


def operand_variants(value, native):
    blocks = value.float().reshape(value.shape[0], -1, 16)
    ideal, effective = get_scales(blocks)
    variants = {
        "qdq_current": Cast2NVFp4e2m1BlockNOSR.quantize_dequantize(value),
        "qdq_float": FloatScaleQDQ.quantize_dequantize(value),
        "qdq_rounded": RoundedScaleQDQ.quantize_dequantize(value),
    }
    report = {name + "_hash": digest(item) for name, item in variants.items()}
    pack = None
    if native:
        pack = pack_fp4_operand(value, decode=True)
        codes, te_effective, decoded = unpack_native(pack, value)
        variants["native_decoded"] = decoded.to(value.dtype)
        report["rounded_scale_vs_te"] = compare(effective, te_effective)
        for name, denominator in (("ideal", ideal), ("rounded", effective), ("te_rounded", te_effective)):
            reconstructed, _ = encode(blocks, denominator)
            report[name + "_code_mismatch"] = (reconstructed != codes).float().mean().item()
        for name, item in variants.items():
            report[name + "_vs_te"] = compare(item, variants["native_decoded"])
    return variants, report, pack


@torch.no_grad()
def capture(args, trajectories):
    model = load_model(SimpleNamespace(
        model=args.model, mode="bf16", attention="sdpa", native=False,
    ))
    phases = {"name": ""}
    inputs = {name: {} for name in LAYERS}

    def register(name):
        def hook(_layer, args):
            value = args[0]
            inputs[name][phases["name"]] = value.detach().reshape(-1, value.shape[-1]).cpu()
        return model.get_submodule(name).register_forward_pre_hook(hook)

    hooks = [register(name) for name in LAYERS]
    try:
        for index in (0, 2):
            row = trajectories[index]
            prompt = torch.tensor([row["prompt_ids"]], device="cuda")
            first = torch.tensor([[row["completion_ids"][0]]], device="cuda")
            phases["name"] = f"row{index}_prefill"
            output = model(input_ids=prompt, use_cache=True)
            phases["name"] = f"row{index}_decode"
            model(input_ids=first, use_cache=True, past_key_values=output.past_key_values)
    finally:
        for hook in hooks:
            hook.remove()
    torch.save(inputs, args.inputs)


@torch.no_grad()
def layer_replay(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    inputs = torch.load(args.inputs, weights_only=True, map_location="cpu")
    result = {}
    with safe_open(args.model / "model.safetensors", framework="pt", device="cpu") as weights:
        for name, inputs_by_phase in inputs.items():
            weight = weights.get_tensor(name + ".weight").cuda()
            w, report, native_w = operand_variants(weight, args.native)
            result[name] = {"weight_hash": digest(weight), "weight": report, "inputs": {}}
            for phase, activation in inputs_by_phase.items():
                activation = activation.cuda()
                x, details, native_x = operand_variants(activation, args.native)
                step = {"input_hash": digest(activation), "shape": list(activation.shape),
                        "operand": details}
                if args.native:
                    native = fp4_mm(activation, weight, packed_left=native_x, packed_right=native_w)
                    same_operands = x["native_decoded"] @ w["native_decoded"].T
                    same_fp32 = (native_x[3][:activation.shape[0]].float()
                                 @ native_w[3][:weight.shape[0]].float().T).bfloat16()
                    matrices = {
                        "native": native, "te_operands_bf16": same_operands,
                        "te_operands_fp32": same_fp32, "qdq_current": x["qdq_current"] @ w["qdq_current"].T,
                        "qdq_float": x["qdq_float"] @ w["qdq_float"].T,
                        "qdq_rounded": x["qdq_rounded"] @ w["qdq_rounded"].T,
                        "te_x_qdq_w": x["native_decoded"] @ w["qdq_current"].T,
                        "qdq_x_te_w": x["qdq_current"] @ w["native_decoded"].T,
                    }
                    step["output_vs_native"] = {key: compare(val, native) for key, val in matrices.items()}
                result[name]["inputs"][phase] = step
    return result


def model_replay(args, trajectories):
    original = Cast2NVFp4e2m1BlockNOSR
    variants = {
        "qdq_current": (original, original),
        "qdq_float": (FloatScaleQDQ, FloatScaleQDQ),
        "qdq_rounded": (RoundedScaleQDQ, RoundedScaleQDQ),
        "rounded_activation": (RoundedScaleQDQ, original),
        "rounded_weight": (original, RoundedScaleQDQ),
        "te_exact": (TENativeDequantQDQ, TENativeDequantQDQ),
    }
    want_native = args.variant == "native"
    model = load_model(SimpleNamespace(
        model=args.model, mode="direct", attention="sdpa", native=want_native,
    ))
    if args.variant == "te_normalized":
        torch.backends.cuda.matmul.allow_tf32 = False
        for layer in model.modules():
            if isinstance(layer, LinearLowbit):
                layer.forward = normalized_te_reference.__get__(layer, type(layer))
    elif not want_native:
        LinearLowbitFunction.q_forward_input, LinearLowbitFunction.q_forward_weight = variants[args.variant]
        for layer in model.modules():
            if isinstance(layer, LinearLowbit):
                layer.cache_quantized_weight = True
    rows = []
    for index, row in enumerate(trajectories):
        depths = {}
        top_tokens = []
        recorded_calls = (0, 1, 2, 9, 17, 25, 32)
        call = 0
        hooks = []
        if args.depth:
            def record_depth(name):
                def hook(_layer, _args, outputs):
                    if call in recorded_calls:
                        hidden = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
                        depths.setdefault(str(call), {})[name] = hidden[0, -1].float().cpu().tolist()
                return hook

            def record_call(_model, _args, outputs):
                nonlocal call
                if call:
                    top_tokens.append(outputs.logits[0, -1].argmax().item())
                call += 1

            for depth in (0, 3, 7, 11, 15, 19, 23, 27):
                name = f"model.layers.{depth}"
                hooks.append(model.get_submodule(name).register_forward_hook(record_depth(str(depth + 1))))
            hooks.append(model.register_forward_hook(record_call))
        try:
            scored = score_trajectory(model, row, False)
        finally:
            for hook in hooks:
                hook.remove()
        scored.pop("full_logits")
        if args.depth:
            scored.update({"depths": depths, "decode_top_tokens": top_tokens})
        rows.append(scored)
        print(f"trajectory {index + 1}/{len(trajectories)}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--trajectories", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--depth", action="store_true")
    parser.add_argument("--variant", choices=(
        "native", "qdq_current", "qdq_float", "qdq_rounded",
        "rounded_activation", "rounded_weight", "te_exact", "te_normalized",
    ))
    args = parser.parse_args()
    torch.set_num_threads(2)
    trajectories = json.loads(args.trajectories.read_text())
    if args.capture:
        capture(args, trajectories)
    if args.variant:
        result = model_replay(args, trajectories)
    else:
        result = layer_replay(args)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
