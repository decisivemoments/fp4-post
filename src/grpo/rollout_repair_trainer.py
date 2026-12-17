"""Repair whole rank-local text groups before TRL scores and normalizes rewards."""

import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import torch
from trl import GRPOTrainer

from qwen_protocol import first_completion, STOPS
from rollout_repair_rules import flag_responses, replay, response_signals


class RepairGRPOTrainer(GRPOTrainer):
    def __init__(self, *, repair_reward, **kwargs):
        super().__init__(**kwargs)
        if (self.use_vllm or self.use_transformers_paged or self.tools or self.environments
                or self.rollout_func is not None or self.is_fsdp_enabled or self.accelerator.state.deepspeed_plugin is None
                or self.accelerator.state.deepspeed_plugin.zero_stage != 2):
            raise ValueError("Rollout repair requires in-process text generation with DeepSpeed ZeRO-2.")
        local_batch = self.args.per_device_train_batch_size * self.args.steps_per_generation
        if self.num_generations != 8 or local_batch % self.num_generations:
            raise ValueError("Rollout repair requires whole G8 groups on each rank.")
        self.repair_reward = repair_reward
        self.repair_inputs = None
        self.repair_rollout = 0
        self.repair_log = Path(self.args.output_dir) / f"rollout-repair-rank{self.accelerator.process_index}.jsonl"

    def _generate_and_score_completions(self, inputs):
        self.repair_inputs = inputs if self.model.training else None
        try:
            return super()._generate_and_score_completions(inputs)
        finally:
            self.repair_inputs = None

    def _repair_rows(self, completions, solutions):
        texts = self.processing_class.batch_decode(completions, skip_special_tokens=True)
        rewards = self.repair_reward([[{"role": "assistant", "content": text}] for text in texts], solutions)
        return [dict(text=text, reward=reward, length=len(ids), finish_reason=(
            "eos" if ids and ids[-1] in getattr(self, "rollout_stops", (self.eos_token_id,)) else
            "length" if len(ids) == self.max_completion_length else "other"
        )) for text, reward, ids in zip(texts, rewards, completions, strict=True)]

    def _generate_single_turn(self, prompt_ids, images, multimodal_fields):
        initial_started = perf_counter()
        original, logprobs, fields = super()._generate_single_turn(prompt_ids, images, multimodal_fields)
        if getattr(self, "rollout_stops", None) == STOPS:
            original = [first_completion(row) for row in original]
        if self.repair_inputs is None:
            return original, logprobs, fields
        if images is not None or multimodal_fields or logprobs is not None or fields:
            raise ValueError("Expected only token IDs from the in-process text sampler.")
        initial_seconds = perf_counter() - initial_started
        group_size = self.num_generations
        solutions = [row["solution"] for row in self.repair_inputs]
        rows = self._repair_rows(original, solutions)
        plans = []
        retry_prompts, retry_solutions = [], []
        for start in range(0, len(prompt_ids), group_size):
            stop = start + group_size
            if (len(prompt_ids[start:stop]) != group_size or
                    any(ids != prompt_ids[start] for ids in prompt_ids[start:stop]) or
                    any(solution != solutions[start] for solution in solutions[start:stop])):
                raise ValueError("TRL assigned a split or noncontiguous prompt group to this rank.")
            single, context = flag_responses([response_signals(row) for row in rows[start:stop]])
            targets = [index for index, reasons in enumerate(single) if reasons]
            targets.extend(index for index, reasons in enumerate(context) if reasons and not single[index])
            plans.append((start, targets, list(map(bool, single))))
            retry_prompts.extend([prompt_ids[start]] * len(targets))
            retry_solutions.extend([solutions[start]] * len(targets))

        retry_started = perf_counter()
        retry_ids = []
        if retry_prompts:
            # Keep retry draws on a separate deterministic stream from later first-pass rollouts.
            device = self.accelerator.device
            retry_seed = self.args.seed + 1_000_003 * (1 + self.repair_rollout) + 97 * self.accelerator.process_index
            with torch.random.fork_rng(devices=[device.index]):
                torch.cuda.manual_seed(retry_seed)
                retry_ids, _, _ = super()._generate_single_turn(retry_prompts, None, {})
                if getattr(self, "rollout_stops", None) == STOPS:
                    retry_ids = [first_completion(row) for row in retry_ids]
        retry_seconds = perf_counter() - retry_started
        retry_rows = self._repair_rows(retry_ids, retry_solutions) if retry_ids else []
        final = original.copy()
        offset = 0
        groups = []
        for start, targets, original_bad in plans:
            stop = offset + len(targets)
            candidates = retry_rows[offset:stop]
            retry_flags, _ = flag_responses([response_signals(row) for row in candidates])
            first = rows[start:start + group_size]
            outcome = replay(first, candidates, targets, original_bad, list(map(bool, retry_flags)), prefer_correct=True)
            for slot, candidate in outcome["swaps"]:
                final[start + slot] = retry_ids[offset + candidate]
            before = int(sum(row["reward"] for row in first))
            after = int(before + outcome["correct_change"])
            groups.append(dict(before_correct=before, after_correct=after, **outcome))
            offset = stop
        if offset != len(retry_ids):
            raise ValueError("Repair candidates did not align with the original prompt groups.")
        with self.repair_log.open("a") as handle:
            handle.write(json.dumps(dict(timestamp=datetime.now().astimezone().isoformat(),
                                         step=self.state.global_step, rollout=self.repair_rollout,
                                         initial_tokens=sum(map(len, original)), retry_tokens=sum(map(len, retry_ids)),
                                         initial_seconds=initial_seconds, retry_seconds=retry_seconds,
                                         groups=groups)) + "\n")
        self.repair_rollout += 1
        return final, logprobs, fields
