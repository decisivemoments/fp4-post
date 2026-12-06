"""Compare calibrated GRPO projections with the frozen NVFP4 replay reference."""

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from grpo import MetisArgs, replace_model_with_metis, set_native_fixed_profile
from Metis.Metis import BitLinear, native_fp4
from replay_fp4_trajectories import replay, write_csv
from study_fp4_scale_mean import AblationLinear, layers, quantiles


def check_gradients():
    args = MetisArgs(native_fp4=True, enable_forward_svd=False,
                     enable_activation_svd=False, enable_backward_svd=False)
    layer = BitLinear(128, 64, args=args, bias=False, dtype=torch.bfloat16)
    layer.native_fixed_amax = torch.tensor(1.5, device="cuda", dtype=torch.bfloat16)
    mean = torch.zeros(128, device="cuda", dtype=torch.bfloat16)
    mean[:16] = 0.5
    layer.native_fixed_mean = mean
    # With zero residual, all of dW must come from the mean compensation.
    input_at_mean = mean.expand(32, -1).contiguous()
    layer(input_at_mean).sum().backward()
    expected_dw = (32 * mean).expand_as(layer.warmup_linear.weight)
    torch.testing.assert_close(layer.warmup_linear.weight.grad, expected_dw, rtol=0.02, atol=0.02)

    clipped = input_at_mean.clone()
    clipped[:, 0] += 2
    clipped.requires_grad_()
    layer(clipped).sum().backward()
    assert not clipped.grad[:, 0].count_nonzero()
    assert clipped.grad[:, 1:].isfinite().all() and clipped.grad[:, 1:].count_nonzero()
    with torch.no_grad():
        before = layer(input_at_mean)
        layer.warmup_linear.weight[:, :16].add_(0.25)
        after = layer(input_at_mean)
        decoded = native_fp4.pack_fp4_operand(layer.warmup_linear.weight, decode=True)[3]
        expected = (decoded @ mean.float()).to(after.dtype).expand_as(after)
        torch.testing.assert_close(after, expected, rtol=0, atol=0)
        assert not torch.equal(before, after)
    print("Native dW mean term, clipped dX, and weight-version cache checks passed", flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.enable_grad():
        check_gradients()
    saved = torch.load(args.input, map_location="cuda", weights_only=True)
    profiles, samples = saved["profiles"], saved["samples"]
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                local_files_only=True).cuda().eval()
    original = layers(model)
    results = []

    def replays():
        return {domain: replay(model, batch["tokens"], batch["mask"], batch["width"], "study", {})
                for domain, batch in samples.items()}

    bf16 = replays()
    reference = {}
    state = {}
    for name, layer in original.items():
        model.set_submodule(name, AblationLinear(layer, profiles[name], "native", state))
    for mode in ("direct", "fixed", "fixed_mean_bias16"):
        state.update(mode=mode, clipped=[], elements=0)
        values = replays()
        reference[mode] = values
        print(f"Reference {mode} complete", flush=True)
    for name, layer in original.items():
        model.set_submodule(name, layer)

    model = replace_model_with_metis(model, MetisArgs(
        native_fp4=True, enable_forward_svd=False, enable_activation_svd=False, enable_backward_svd=False,
    )).eval()
    profiles = torch.load(args.input, map_location="cpu", weights_only=True)["profiles"]
    for mode in reference:
        if mode != "direct":
            set_native_fixed_profile(model, profiles, mode)
        for domain, (full, decode) in replays().items():
            valid = samples[domain]["valid"].cpu()
            ref_full, ref_decode = reference[mode][domain]
            bf_full, bf_decode = bf16[domain]
            delta = (full - decode).abs()[valid]
            full_diff = (full - ref_full).abs()[valid]
            decode_diff = (decode - ref_decode).abs()[valid]
            p50, p95, p99 = quantiles(delta)
            results.append(dict(
                mode=mode, domain=domain, tokens=delta.numel(), mismatch_p50=p50, mismatch_p95=p95,
                mismatch_p99=p99, mismatch_max=delta.max().item(), exact_tokens=int(delta.eq(0).sum()),
                decode_bf16_mae=(decode - bf_decode).abs()[valid].mean().item(),
                full_bf16_mae=(full - bf_full).abs()[valid].mean().item(),
                decode_max_vs_replay=decode_diff.max().item(), full_max_vs_replay=full_diff.max().item(),
            ))
            print(results[-1], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, results)


if __name__ == "__main__":
    main()
