"""Choose a fast single-GPU batch size for the BF16 downstream panel."""

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import GenerationConfig, StoppingCriteria

from eval_native_fixed_grpo import load_eval_model
from rollout_cuda_graph import generate_with_cuda_graph


class StopAfter(StoppingCriteria):
    def __init__(self, length):
        self.length = length

    def __call__(self, input_ids, scores, **kwargs):
        return input_ids.shape[1] >= self.length


@torch.inference_mode()
def measure(model, tokenizer, batch, prompt_tokens, generated_tokens):
    if hasattr(model, "_cache"):
        del model._cache
    gc.collect()
    torch.cuda.empty_cache()
    tokens = tokenizer.encode("Consider this mathematical problem and explain your reasoning.")
    prompt = (tokens * (prompt_tokens // len(tokens) + 1))[:prompt_tokens]
    ids = torch.tensor(prompt, device="cuda").repeat(batch, 1)
    mask = torch.ones_like(ids)
    config = GenerationConfig(
        do_sample=False, use_cache=True, max_new_tokens=2048, min_new_tokens=generated_tokens,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=model.generation_config.eos_token_id,
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    generate_with_cuda_graph(
        model, model.generate, input_ids=ids, attention_mask=mask, generation_config=config,
        do_sample=False, top_k=0, top_p=1.0,
        stopping_criteria=[StopAfter(prompt_tokens + generated_tokens)],
    )
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    return dict(batch=batch, seconds=seconds, tokens_per_second=batch * generated_tokens / seconds,
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model, tokenizer = load_eval_model(args.model, args.checkpoint, "bf16", None)
    measure(model, tokenizer, 4, 256, 8)
    results, viable = [], []
    for batch in (16, 32, 64, 96, 128, 192):
        try:
            timing = measure(model, tokenizer, batch, 512, 128)
            print(json.dumps(timing), flush=True)
            results.append(timing)
        except torch.OutOfMemoryError:
            print(f"Batch {batch} exhausted memory on the throughput probe", flush=True)
            break
    for timing in sorted(results, key=lambda row: row["tokens_per_second"], reverse=True):
        try:
            capacity = measure(model, tokenizer, timing["batch"], 3072, 3)
            free, total = torch.cuda.mem_get_info()
            external = total - free - torch.cuda.memory_reserved()
            capacity["fits"] = capacity["peak_reserved_bytes"] + external < 0.94 * total
            viable.append(capacity)
            print(json.dumps(capacity), flush=True)
            if capacity["fits"]:
                break
        except torch.OutOfMemoryError:
            print(f"Batch {timing['batch']} exhausted memory on the long-prompt probe", flush=True)
    selected = next((row["batch"] for row in viable if row["fits"]), None)
    summary = dict(model=str(args.model), checkpoint=str(args.checkpoint), selected_batch=selected,
                   throughput_probe=results, long_prompt_probe=viable, torch_version=str(torch.__version__))
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    if selected is None:
        raise RuntimeError("No measured batch passed the long-prompt memory probe")
    print(f"Selected BF16 downstream batch={selected}", flush=True)


if __name__ == "__main__":
    main()
