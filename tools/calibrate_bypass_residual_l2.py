"""Add a residual-L2 mask to a saved BF16 rollout calibration."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from calibrate_advantage_bypass import layers, native_fp4, replay_batch
from summarize_native_fixed_grpo import jsonl_rows


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    saved = torch.load(args.source / "profiles.pt", map_location="cuda", weights_only=True)
    metadata = saved["metadata"]
    budget = metadata["budget"]
    group_ids = set(metadata["scored_prompt_ids"])
    rows = [row for row in jsonl_rows(args.source / "bf16-rollouts.jsonl")
            if row["prompt_id"] in group_ids and row["reward"] is not None]
    if len(rows) != metadata["scored_responses"]:
        raise ValueError("Saved BF16 trajectories do not match the calibration metadata")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                local_files_only=True).cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left", local_files_only=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    projections = layers(model)
    if projections.keys() != saved["profiles"].keys() or projections.keys() != saved["scores"].keys():
        raise ValueError("Calibration and model must contain the same projections")
    scores = {name: torch.zeros_like(score["channels"], dtype=torch.float32)
              for name, score in saved["scores"].items()}

    def accumulate(name):
        channels = saved["scores"][name]["channels"]
        bound = saved["profiles"][name]["bounds"][None]

        def hook(module, inputs):
            raw = inputs[0].flatten(0, 1)
            packed = native_fp4.pack_fp4_operand(native_fp4.condition_fp4_input(raw, bound))
            quantized = native_fp4.decode_fp4_columns(packed, channels, raw.shape[0])
            error = raw.index_select(-1, channels).float() - quantized
            scores[name].add_(error[valid].square().sum(0))

        return hook

    handles = [layer.register_forward_pre_hook(accumulate(name)) for name, layer in projections.items()]
    try:
        # Preserve the original response order and two-response replay batches.
        for start in range(0, len(rows), 2):
            inputs, _ = replay_batch(rows[start:start + 2], pad_id)
            valid = inputs["attention_mask"].flatten().bool()
            model(**inputs, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()

    overlap = {"variance": [], "error": []}
    for name, score in scores.items():
        diagnostics = saved["scores"][name]
        channels = diagnostics["channels"]
        if not torch.isfinite(score).all() or channels.numel() < budget:
            raise ValueError(f"Invalid residual scores for {name}")
        mask = channels[score.argsort(descending=True, stable=True)[:budget]].sort().values
        masks = saved["profiles"][name]["channel_sets"]
        masks["residual_l2"] = mask
        diagnostics["residual_l2_squared"] = score
        for mode, values in overlap.items():
            values.append(int(torch.isin(mask, masks[mode]).sum()))

    metadata["residual_l2_source"] = str(args.source)
    metadata["residual_l2_mean_overlap"] = {mode: sum(values) / len(values) for mode, values in overlap.items()}
    torch.save(saved, args.output / "profiles.pt")
    (args.output / "calibration.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(metadata["residual_l2_mean_overlap"], flush=True)


if __name__ == "__main__":
    main()
