"""Record selected on-policy completions before their optimizer update."""

import json
from pathlib import Path

import torch
from transformers import LogitsProcessorList


class _TokenLogprobs:
    def __init__(self, rows):
        self.rows = rows
        self.previous = None
        self.chosen = []

    def __call__(self, input_ids, scores):
        self.finish(input_ids)
        self.previous = scores[:self.rows].float().log_softmax(dim=-1)
        return scores

    def finish(self, ids):
        if self.previous is not None:
            self.chosen.append(self.previous.gather(-1, ids[:self.rows, -1:]).squeeze(-1))
            self.previous = None


class SameWeightLogprobs:
    def __init__(self, output_dir, rows, rank):
        self.rows = rows
        self.path = Path(output_dir) / f"same-weight-logprobs-rank{rank}.jsonl"
        self.seen = set()

    @torch.no_grad()
    def record(self, model, generate, args, kwargs, step, *, sample_keys=None):
        self.seen.add(step)
        prompt = kwargs["input_ids"][:self.rows]
        prompt_mask = kwargs["attention_mask"][:self.rows]
        config = kwargs["generation_config"]
        raw, behavior = _TokenLogprobs(self.rows), _TokenLogprobs(self.rows)
        original_processors = model._get_logits_processor
        prior_override = "_get_logits_processor" in vars(model)

        def processors(*processor_args, **processor_kwargs):
            original = original_processors(*processor_args, **processor_kwargs)
            return LogitsProcessorList([raw, *original, behavior])

        model._get_logits_processor = processors
        try:
            result = generate(*args, **kwargs)
        finally:
            if prior_override:
                model._get_logits_processor = original_processors
            else:
                del model._get_logits_processor

        sequences = result[:self.rows]
        raw.finish(sequences)
        behavior.finish(sequences)
        completion = sequences[:, prompt.shape[1]:]
        raw_values = torch.stack(raw.chosen, dim=1)
        behavior_values = torch.stack(behavior.chosen, dim=1)
        if raw_values.shape != completion.shape or behavior_values.shape != completion.shape:
            raise RuntimeError("Generated tokens and captured log-probs have different shapes.")
        eos = torch.isin(completion, torch.as_tensor(config.eos_token_id, device=completion.device))
        valid = eos.cumsum(dim=1).eq(eos.long())
        mask = torch.cat((prompt_mask, valid.to(prompt_mask.dtype)), dim=1)
        width = completion.shape[1]

        def recompute(position_ids=None):
            logits = model(input_ids=sequences, attention_mask=mask, position_ids=position_ids,
                           use_cache=False, logits_to_keep=width + 1).logits
            full = []
            for start in range(0, width, 32):
                tokens = completion[:, start:start + 32]
                scores = logits[:, start:start + tokens.shape[1]].float()
                full.append(scores.log_softmax(dim=-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1))
            return torch.cat(full, dim=1)

        full = recompute()
        positions = mask.cumsum(-1).sub(1).masked_fill(mask.eq(0), 1)
        aligned = recompute(positions)

        with self.path.open("a") as handle:
            for i, (prompt_row, prompt_valid, ids, valid_row, raw_row, behavior_row, full_row, aligned_row) in enumerate(zip(
                prompt, prompt_mask.bool(), completion, valid, raw_values, behavior_values, full, aligned, strict=True,
            )):
                row = dict(optimizer_step=step, row=i, prompt_width=prompt.shape[1], rollout_batch_size=result.shape[0],
                           prompt_ids=prompt_row[prompt_valid].tolist(),
                           completion_ids=ids[valid_row].tolist(), rollout_raw=raw_row[valid_row].tolist(),
                           rollout_behavior=behavior_row[valid_row].tolist(), train_raw=full_row[valid_row].tolist(),
                           position_aligned_raw=aligned_row[valid_row].tolist())
                if sample_keys is not None:
                    row.update(sample_keys[i])
                handle.write(json.dumps(row, allow_nan=False) + "\n")
        return result
