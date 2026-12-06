"""Time eager and CUDA Graph Native FP4 rollout at the same batch and token counts."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from grpo import MetisArgs, replace_model_with_metis, set_native_fixed_profile
from rollout_cuda_graph import generate_with_cuda_graph


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt-batch", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--mode", choices=("direct", "fixed", "fixed_mean_bias16"), default="fixed_mean_bias16")
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--path", action="append", choices=("eager_dynamic", "eager_static", "graph_static"))
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                local_files_only=True).cuda().eval()
    model = replace_model_with_metis(model, MetisArgs(native_fp4=True, enable_forward_svd=False,
                                                     enable_activation_svd=False, enable_backward_svd=False)).eval()
    if args.mode != "direct":
        saved = torch.load(args.calibration, map_location="cpu", weights_only=True)
        set_native_fixed_profile(model, saved["profiles"], args.mode)
    batch = torch.load(args.prompt_batch, map_location="cuda", weights_only=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    batch["input_ids"] = batch["input_ids"].masked_fill(batch["attention_mask"].eq(0), pad_id)
    batch_size, prompt_width = batch["input_ids"].shape

    def roll(path, tokens):
        config = GenerationConfig(pad_token_id=pad_id, eos_token_id=tokenizer.eos_token_id,
                                  do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                                  min_new_tokens=tokens, max_new_tokens=tokens, use_cache=True)
        if path == "graph_static":
            return generate_with_cuda_graph(model, model.generate, **batch, generation_config=config)
        return model.generate(**batch, generation_config=config, cache_implementation=path.removeprefix("eager_"),
                              disable_compile=True)

    paths = args.path or ("eager_dynamic", "eager_static", "graph_static")
    supported = []
    for path in paths:
        try:
            roll(path, 8)
        except (RuntimeError, ValueError) as exc:
            print(json.dumps(dict(model=args.model, mode=args.mode, path=path, error=str(exc))), flush=True)
        else:
            supported.append(path)
    if not supported:
        raise RuntimeError("No requested rollout path completed warm-up.")
    for i in range(args.repeats):
        order = supported if i % 2 == 0 else list(reversed(supported))
        for path in order:
            torch.manual_seed(42)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            output = roll(path, args.tokens)
            torch.cuda.synchronize()
            seconds = perf_counter() - start
            generated = output.shape[1] - prompt_width
            if generated != args.tokens:
                raise RuntimeError(f"Expected {args.tokens} tokens, got {generated}")
            print(json.dumps(dict(model=args.model, mode=args.mode, path=path, repeat=i, batch=batch_size,
                                  prompt_width=prompt_width, new_tokens=generated, seconds=seconds,
                                  tokens_per_second=batch_size * generated / seconds,
                                  peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)), flush=True)


if __name__ == "__main__":
    main()
