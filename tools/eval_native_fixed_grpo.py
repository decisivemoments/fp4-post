"""Evaluate a reproducible held-out DeepMath panel before or after GRPO."""

import argparse
from hashlib import sha256
import json
import random
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from grpo import BitLinear, MetisArgs, custom_accuracy_reward, replace_model_with_metis, set_native_fixed_profile
from rollout_cuda_graph import generate_with_cuda_graph
from same_weight_logprobs import SameWeightLogprobs


BYPASS_MODES = {
    "fixed_peak_bypass16": "peak",
    "fixed_variance_bypass16": "variance",
    "fixed_error_bypass16": "error",
    "fixed_advantage_bypass16": "advantage",
    "dynamic_peak_bypass16": "peak",
}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--mode", choices=("bf16", "direct", "fixed", "fixed_mean_bias16", *BYPASS_MODES),
                        required=True)
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--batch", type=int, default=8, help="Number of prompts per generation batch.")
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--fused-rowwise", action="store_true",
                        help="Fuse the ordered FP32 correction of the fixed-scale bypass modes.")
    parser.add_argument("--capture-tim", action="store_true",
                        help="Record same-weight TIM and generation timing in the output directory.")
    args = parser.parse_args()
    if (args.mode.startswith("fixed") or args.mode in BYPASS_MODES) and args.calibration is None:
        parser.error("--calibration is required for fixed-scale and bypass modes")
    if args.mode in BYPASS_MODES:
        if args.checkpoint is not None:
            parser.error("Bypass modes evaluate the initial model at step zero")
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)

    table = pq.read_table(args.shard, columns=["prompt", "solution"])
    indices = random.Random(123).sample(range(len(table)), args.count)
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left", local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                local_files_only=True).cuda().eval()
    if args.mode != "bf16":
        model = replace_model_with_metis(model, MetisArgs(native_fp4=True, enable_forward_svd=False,
                                                         enable_activation_svd=False, enable_backward_svd=False)).eval()
    if args.checkpoint is not None:
        model.load_state_dict(load_file(args.checkpoint / "model.safetensors"))
    if args.mode in ("fixed", "fixed_mean_bias16"):
        saved = torch.load(args.calibration, map_location="cpu", weights_only=True)
        set_native_fixed_profile(model, saved["profiles"], args.mode)
    if args.mode in BYPASS_MODES:
        from probe_native_peak_bypass import BypassProjection

        saved = torch.load(args.calibration, map_location="cuda", weights_only=True)
        dynamic = args.mode == "dynamic_peak_bypass16"
        reduction = "fp32_gemm" if dynamic else "rowwise_fused" if args.fused_rowwise else "rowwise_fp32"
        state = {"mode": reduction, "phase": None}
        # Build the same Metis modules first so all four modes start sampling
        # from the same CUDA RNG state after module initialization.
        projections = {name: layer.warmup_linear for name, layer in model.named_modules()
                       if isinstance(layer, BitLinear)}
        if projections.keys() != saved["profiles"].keys():
            raise ValueError("Calibration and model must contain the same projections.")
        warmed = set()
        for name, layer in projections.items():
            profile = saved["profiles"][name]
            key = BYPASS_MODES[args.mode]
            if key != "peak":
                profile = dict(profile, peak_channels=profile["channel_sets"][key])
            projection = BypassProjection(layer, profile, name, state, dynamic_scale=dynamic).eval()
            model.set_submodule(name, projection)
            if reduction == "rowwise_fused" and layer.out_features not in warmed:
                from native_bypass_kernels import rowwise_correction

                weight = projection.correction_weight
                rowwise_correction(weight.new_zeros((1, weight.shape[1])), weight)
                warmed.add(layer.out_features)
    config = GenerationConfig(
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=args.max_new_tokens, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
        use_cache=True,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    timing_path = args.output.with_suffix(".batches.jsonl")
    trace = SameWeightLogprobs(args.output.parent, args.batch * args.generations, rank=0) if args.capture_tim else None
    if trace is not None and (trace.path.exists() or timing_path.exists() or args.output.exists()):
        raise FileExistsError("Use a fresh output directory for a timed TIM evaluation.")
    if trace is not None:
        print(f"Sampling CUDA RNG sha256={sha256(bytes(torch.cuda.get_rng_state())).hexdigest()}", flush=True)

    def generate(**kwargs):
        if args.cuda_graph:
            return generate_with_cuda_graph(model, model.generate, **kwargs)
        return model.generate(**kwargs)

    with args.output.open("w") as handle:
        for start in range(0, len(indices), args.batch):
            batch_ids = indices[start:start + args.batch]
            prompts = [table["prompt"][i].as_py() for i in batch_ids for _ in range(args.generations)]
            solutions = [table["solution"][i].as_py() for i in batch_ids for _ in range(args.generations)]
            inputs = tokenizer.apply_chat_template(prompts, tokenize=True, return_dict=True, return_tensors="pt",
                                                   padding=True, add_generation_prompt=True).to("cuda")
            kwargs = dict(**inputs, generation_config=config)
            if trace is None:
                output = generate(**kwargs)
            else:
                def timed_generate(**generation_inputs):
                    torch.cuda.synchronize()
                    begin = perf_counter()
                    result = generate(**generation_inputs)
                    torch.cuda.synchronize()
                    timing["rollout_seconds"] = perf_counter() - begin
                    return result

                sample_keys = [dict(prompt_id=prompt_id, generation=generation)
                               for prompt_id in batch_ids for generation in range(args.generations)]
                timing = dict(batch_start=start, prompts=len(batch_ids))
                output = trace.record(model, timed_generate, (), kwargs, 0, sample_keys=sample_keys)
            generated = output[:, inputs.input_ids.shape[1]:]
            eos = torch.isin(generated, torch.as_tensor(config.eos_token_id, device=generated.device))
            valid = eos.cumsum(dim=1).eq(eos.long())
            tokens = [ids[mask].tolist() for ids, mask in zip(generated, valid, strict=True)]
            texts = tokenizer.batch_decode(tokens, skip_special_tokens=True)
            rewards = custom_accuracy_reward([[{"role": "assistant", "content": text}] for text in texts], solutions)
            for idx, (ids, text, reward) in enumerate(zip(tokens, texts, rewards, strict=True)):
                row = dict(prompt_id=batch_ids[idx // args.generations], generation=idx % args.generations,
                           reward=reward, length=len(ids), terminated=bool(ids and ids[-1] == tokenizer.eos_token_id),
                           text=text)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            if trace is not None:
                timing.update(generated_tokens=sum(map(len, tokens)), decode_iterations=generated.shape[1])
                with timing_path.open("a") as batch_handle:
                    batch_handle.write(json.dumps(timing, allow_nan=False) + "\n")
            print(f"Evaluated {start + len(batch_ids)}/{len(indices)} prompts", flush=True)


if __name__ == "__main__":
    main()
