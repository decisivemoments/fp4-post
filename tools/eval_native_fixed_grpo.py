"""Evaluate a reproducible held-out DeepMath panel before or after GRPO."""

import argparse
from hashlib import sha256
import json
import random
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from transformers.modeling_utils import load_sharded_checkpoint

from grpo import BitLinear, MetisArgs, custom_accuracy_reward, replace_model_with_metis, set_native_fixed_profile
from rollout_cuda_graph import generate_with_cuda_graph
from same_weight_logprobs import SameWeightLogprobs


BYPASS_MODES = {
    "fixed_peak_bypass16": "peak",
    "fixed_variance_bypass16": "variance",
    "fixed_error_bypass16": "error",
    "fixed_residual_l2_bypass16": "residual_l2",
    "fixed_advantage_bypass16": "advantage",
    "dynamic_peak_bypass16": "peak",
}


def load_dense_training_checkpoint(model, checkpoint):
    index = checkpoint / "model.safetensors.index.json"
    shards = (sorted(set(json.loads(index.read_text())["weight_map"].values()))
              if index.is_file() else ["model.safetensors"])
    state = model.state_dict()
    loaded = set()
    with torch.no_grad():
        for shard in shards:
            with safe_open(checkpoint / shard, framework="pt", device="cpu") as weights:
                for key in weights.keys():
                    name = key.replace(".warmup_linear.", ".")
                    if name in loaded or name not in state:
                        raise ValueError(f"Unexpected or duplicate checkpoint tensor {key}")
                    source = weights.get_tensor(key)
                    if source.shape != state[name].shape:
                        raise ValueError(f"Shape mismatch for checkpoint tensor {key}")
                    state[name].copy_(source)
                    loaded.add(name)
    if missing := state.keys() - loaded:
        raise ValueError(f"Missing checkpoint tensors: {sorted(missing)}")
    print(f"Loaded {len(loaded)} checkpoint tensors for dense BF16 inference", flush=True)


def load_eval_model(model_path, checkpoint, mode, calibration):
    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left", local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16,
                                                local_files_only=True).cuda().eval()
    if mode != "bf16":
        moving_svd = mode == "moving_mean_64_w_svd"
        svd_options = dict(forward_svd_rank=64, cache_quantized_weight=False) if moving_svd else {}
        metis_args = MetisArgs(native_fp4=True, enable_forward_svd=moving_svd,
                              enable_activation_svd=False, enable_backward_svd=False, **svd_options)
        model = replace_model_with_metis(model, metis_args).eval()
        if moving_svd:
            layers = [layer for layer in model.modules() if isinstance(layer, BitLinear)]
            if not layers or not all(hasattr(layer, "native_moving_mean_width") for layer in layers):
                raise RuntimeError("The model snapshot does not support native moving mean")
            for layer in layers:
                layer.native_moving_mean_width = 64
    if checkpoint is not None:
        if mode == "bf16":
            load_dense_training_checkpoint(model, checkpoint)
        elif (checkpoint / "model.safetensors").is_file():
            model.load_state_dict(load_file(checkpoint / "model.safetensors"))
        else:
            load_sharded_checkpoint(model, checkpoint, prefer_safe=True)
    if mode == "dynamic_local_mean_16":
        for layer in model.modules():
            if isinstance(layer, BitLinear):
                layer.native_local_mean16 = True
    if mode in ("fixed", "fixed_mean_bias16"):
        saved = torch.load(calibration, map_location="cpu", weights_only=True)
        set_native_fixed_profile(model, saved["profiles"], mode)
    return model, tokenizer


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--mode", choices=("bf16", "direct", "fixed", "fixed_mean_bias16",
                                           "dynamic_local_mean_16", "moving_mean_64_w_svd", *BYPASS_MODES),
                        required=True)
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--batch", type=int, default=8, help="Number of prompts per generation batch.")
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt-manifest", type=Path, help="JSON list of held-out prompt IDs in evaluation order.")
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--fused-rowwise", action="store_true",
                        help="Fuse the ordered FP32 correction of the fixed-scale bypass modes.")
    parser.add_argument("--capture-tim", action="store_true",
                        help="Record same-weight TIM and generation timing in the output directory.")
    parser.add_argument("--capture-timing", action="store_true", help="Record generation timing without TIM replay.")
    parser.add_argument("--save-token-ids", action="store_true", help="Save response token IDs and the ending reason.")
    parser.add_argument("--capture-token-distributions", action="store_true",
                        help="Save each sampled token's log-probability and the sampling entropy in nats.")
    args = parser.parse_args()
    moving_svd = args.mode == "moving_mean_64_w_svd"
    if moving_svd and not args.cuda_graph:
        parser.error("Moving Mean64 with W-SVD requires --cuda-graph")
    if (args.mode.startswith("fixed") or args.mode in BYPASS_MODES) and args.calibration is None:
        parser.error("--calibration is required for fixed-scale and bypass modes")
    if args.mode in BYPASS_MODES:
        if args.checkpoint is not None:
            parser.error("Bypass modes evaluate the initial model at step zero")
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)

    table = pq.read_table(args.shard, columns=["prompt", "solution"])
    indices = random.Random(123).sample(range(len(table)), args.count)
    if args.prompt_manifest is not None:
        indices = json.loads(args.prompt_manifest.read_text())
        if (len(indices) != args.count or any(type(i) is not int or not 0 <= i < len(table) for i in indices)
                or len(set(indices)) != len(indices)):
            parser.error("Prompt manifest must contain --count different valid shard row IDs")
    model, tokenizer = load_eval_model(args.model, args.checkpoint, args.mode, args.calibration)
    if args.mode in BYPASS_MODES:
        from probe_native_peak_bypass import BypassProjection

        saved = torch.load(args.calibration, map_location="cuda", weights_only=True)
        dynamic = args.mode == "dynamic_peak_bypass16"
        reduction = "fp32_gemm" if dynamic else "rowwise_fused" if args.fused_rowwise else "rowwise_fp32"
        state = {"mode": reduction, "phase": None}
        # Match Metis initialization on the other FP4 paths so each mode
        # uses the same starting CUDA RNG state.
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
    generation_options = {}
    if moving_svd:
        # Transformers otherwise replaces values equal to library defaults with model defaults.
        generation_options["use_model_defaults"] = False

    args.output.parent.mkdir(parents=True, exist_ok=True)
    timing_path = args.output.with_suffix(".batches.jsonl")
    trace = SameWeightLogprobs(args.output.parent, args.batch * args.generations, rank=0) if args.capture_tim else None
    capture_timing = args.capture_timing or trace is not None
    if capture_timing and (timing_path.exists() or args.output.exists() or (trace is not None and trace.path.exists())):
        raise FileExistsError("Use a fresh output directory for a timed evaluation.")
    if capture_timing:
        print(f"Sampling CUDA RNG sha256={sha256(bytes(torch.cuda.get_rng_state())).hexdigest()}", flush=True)

    def generate(**kwargs):
        if args.cuda_graph:
            if moving_svd:
                def set_mean_phase(phase):
                    BitLinear.rollout_mean_phase = phase

                return generate_with_cuda_graph(model, model.generate, set_mean_phase=set_mean_phase, **kwargs)
            return generate_with_cuda_graph(model, model.generate, **kwargs)
        return model.generate(**kwargs)

    panel_started = perf_counter()
    with args.output.open("w") as handle:
        for start in range(0, len(indices), args.batch):
            batch_ids = indices[start:start + args.batch]
            prompts = [table["prompt"][i].as_py() for i in batch_ids for _ in range(args.generations)]
            solutions = [table["solution"][i].as_py() for i in batch_ids for _ in range(args.generations)]
            inputs = tokenizer.apply_chat_template(prompts, tokenize=True, return_dict=True, return_tensors="pt",
                                                   padding=True, add_generation_prompt=True).to("cuda")
            kwargs = dict(**inputs, generation_config=config, **generation_options)
            token_stats = None
            if args.capture_token_distributions:
                from rollout_token_stats import RolloutTokenStats

                token_stats = RolloutTokenStats()
                kwargs["logits_processor"] = [token_stats]
            if not capture_timing:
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
                output = (timed_generate(**kwargs) if trace is None else
                          trace.record(model, timed_generate, (), kwargs, 0, sample_keys=sample_keys))
            generated = output[:, inputs.input_ids.shape[1]:]
            eos = torch.isin(generated, torch.as_tensor(config.eos_token_id, device=generated.device))
            valid = eos.cumsum(dim=1).eq(eos.long())
            tokens = [ids[mask].tolist() for ids, mask in zip(generated, valid, strict=True)]
            if token_stats is not None:
                logprobs, entropies = token_stats.finish(generated)
                if not (torch.isfinite(logprobs[valid]).all() and torch.isfinite(entropies[valid]).all()):
                    raise ValueError(f"Non-finite sampling statistics in batch at prompt offset {start}.")
                logprobs = logprobs.cpu().tolist()
                entropies = entropies.cpu().tolist()
            texts = tokenizer.batch_decode(tokens, skip_special_tokens=True)
            rewards = custom_accuracy_reward([[{"role": "assistant", "content": text}] for text in texts], solutions)
            for idx, (ids, text, reward) in enumerate(zip(tokens, texts, rewards, strict=True)):
                row = dict(prompt_id=batch_ids[idx // args.generations], generation=idx % args.generations,
                           reward=reward, length=len(ids), terminated=bool(ids and ids[-1] == tokenizer.eos_token_id),
                           text=text)
                if args.save_token_ids or token_stats is not None:
                    row["token_ids"] = ids
                    row["finish_reason"] = (
                        "eos" if row["terminated"] else "length" if len(ids) == args.max_new_tokens else "other"
                    )
                if token_stats is not None:
                    row["sampled_token_logprobs"] = logprobs[idx][:len(ids)]
                    row["token_entropy_nats"] = entropies[idx][:len(ids)]
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            if capture_timing:
                timing.update(generated_tokens=sum(map(len, tokens)), decode_iterations=generated.shape[1])
                with timing_path.open("a") as batch_handle:
                    batch_handle.write(json.dumps(timing, allow_nan=False) + "\n")
            completed = start + len(batch_ids)
            elapsed = perf_counter() - panel_started
            print(f"Evaluated {completed}/{len(indices)} prompts elapsed={elapsed:.1f}s "
                  f"eta={elapsed * (len(indices) - completed) / completed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
