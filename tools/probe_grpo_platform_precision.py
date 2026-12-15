"""Replay fixed GRPO tokens and layer gradients on a single device."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM


def digest(tensor):
    values = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(values.tobytes()).hexdigest()


def sample_values(tensor, count=384):
    flat = tensor.detach().reshape(-1)
    indices = (torch.arange(count, device=flat.device) * 104729 + 13) % flat.numel()
    return flat[indices].float().cpu().tolist()


def load_model(args):
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation=args.attention,
    ).cuda()
    if args.mode != "bf16":
        from Metis.Metis import BitLinear
        from grpo import MetisArgs, replace_model_with_metis

        svd = args.mode == "svd"
        metis = MetisArgs(
            native_fp4=args.native, enable_forward_svd=svd, forward_svd_rank=64 if svd else 0,
            enable_activation_svd=False, enable_backward_svd=False, cache_quantized_weight=False,
        )
        torch.manual_seed(42)
        model = replace_model_with_metis(model, metis)
        if svd:
            model.load_state_dict(load_file(args.checkpoint), strict=True)
            for layer in model.modules():
                if isinstance(layer, BitLinear):
                    layer.native_moving_mean_width = 64
                    if not args.native:
                        layer.ulinear.to(device="cuda", dtype=layer.compute_dtype)
            model.cuda()
    return model.eval()


@torch.no_grad()
def score_trajectory(model, trajectory, moving):
    from Metis.Metis import BitLinear

    prompt = torch.tensor([trajectory["prompt_ids"]], device="cuda")
    completion = torch.tensor([trajectory["completion_ids"][:32]], device="cuda")
    input_ids = torch.cat((prompt, completion), dim=-1)
    start = prompt.shape[-1] - 1
    full = model(input_ids=input_ids, use_cache=False).logits
    full = full[0, start:start + completion.shape[-1]].float()
    full_lp = full.log_softmax(dim=-1).gather(1, completion.T).squeeze(-1)
    for layer in model.modules():
        if isinstance(layer, BitLinear):
            layer.mean_cache.clear()
            if layer.activation_group is not None:
                layer.activation_group["mean_cache"].clear()
    incremental = []
    try:
        if moving:
            BitLinear.rollout_mean_phase = "prefill"
        output = model(input_ids=prompt, use_cache=True)
        for index in range(completion.shape[-1]):
            scores = output.logits[0, -1].float().log_softmax(dim=-1)
            incremental.append(scores[completion[0, index]])
            if index + 1 < completion.shape[-1]:
                if moving:
                    BitLinear.rollout_mean_phase = "decode"
                output = model(
                    input_ids=completion[:, index:index + 1],
                    past_key_values=output.past_key_values, use_cache=True,
                )
    finally:
        BitLinear.rollout_mean_phase = None
    return {
        "tokens": completion.shape[-1],
        "full_logprob": full_lp.cpu().tolist(),
        "decode_logprob": torch.stack(incremental).cpu().tolist(),
        "full_logits": sample_values(full),
    }


def fixed_operands(in_features, out_features):
    # Integer-valued generation on the CPU is identical across the two builds.
    def tensor(width, distance):
        count = 128 * width
        value = (torch.arange(count, dtype=torch.int64) * distance + 107) % 65521
        return ((value.remainder(2047).float() - 1023) / 1024).reshape(1, 128, width).bfloat16()

    return tensor(in_features, 104729), tensor(out_features, 99991)


def layer_backward(model, name):
    layer = model.get_submodule(name)
    if hasattr(layer, "warmup_linear"):
        weight = layer.warmup_linear.weight
    else:
        weight = layer.weight
    gradients = dict(layer.named_parameters())
    x_cpu, g_cpu = fixed_operands(weight.shape[1], weight.shape[0])
    result = {
        "input_sha256": digest(x_cpu), "upstream_sha256": digest(g_cpu),
        "weight_sha256": digest(weight),
    }
    metrics = []
    for seed in (42, 43, 44):
        torch.manual_seed(seed)
        x = x_cpu.cuda().requires_grad_()
        layer.zero_grad(set_to_none=True)
        y = layer(x)
        y.backward(g_cpu.cuda())
        row = {"seed": seed, "output": sample_values(y), "dgrad": sample_values(x.grad)}
        row["wgrad"] = {
            key: sample_values(param.grad) for key, param in gradients.items() if param.grad is not None
        }
        metrics.append(row)
    return result | {"measurements": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mode", choices=("bf16", "direct", "svd"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--attention", choices=("sdpa", "eager"), default="sdpa")
    parser.add_argument("--trajectories", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "svd" and args.checkpoint is None:
        parser.error("--mode svd requires --checkpoint")
    torch.set_num_threads(2)
    model = load_model(args)
    trajectories = json.loads(args.trajectories.read_text())
    output = {"mode": args.mode, "native": args.native, "device": torch.cuda.get_device_name(0)}
    output["trajectories"] = []
    for index, row in enumerate(trajectories):
        output["trajectories"].append(score_trajectory(model, row, args.mode == "svd"))
        print(f"trajectory {index + 1}/{len(trajectories)} done", flush=True)
    output["layers"] = {
        name: layer_backward(model, name) for name in (
            "model.layers.0.self_attn.q_proj", "model.layers.12.mlp.down_proj"
        )
    }
    args.output.write_text(json.dumps(output) + "\n")


if __name__ == "__main__":
    main()
