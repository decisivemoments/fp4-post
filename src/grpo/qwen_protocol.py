"""Qwen3 Transformers rollouts. Only trim generated tokens, never left-padded prompts."""
STOPS = (151645, 151643)


def check_tokens(tok):
    names = ('<|im_end|>', '<|endoftext|>')
    if (tok.eos_token_id, tok.pad_token_id) != STOPS or tuple(tok.convert_tokens_to_ids(list(names))) != STOPS:
        raise ValueError("Unexpected Qwen3 stop or pad IDs")


def first_completion(row):
    for i, token in enumerate(row):
        if token in STOPS:
            return row[:i + 1]
    return row


def configure(args):
    args.chat_template_kwargs = dict(args.chat_template_kwargs or {}, enable_thinking=False)
    args.generation_kwargs = dict(args.generation_kwargs or {}, eos_token_id=list(STOPS))


class DualStopMixin:
    rollout_stops = STOPS

    def _generate_single_turn(self, *args, **kwargs):
        # TRL 0.26 returns prompts too. Both versions initially trim only im_end.
        result = list(super()._generate_single_turn(*args, **kwargs))
        if len(result) not in (3, 4):
            raise RuntimeError("Unexpected TRL generation result")
        rows = result[-3] = [first_completion(row) for row in result[-3]]
        if result[-2] is not None:
            if len(result[-2]) != len(rows):
                raise ValueError("Mismatched rollout logprobs")
            result[-2] = [lp[:len(row)] for lp, row in zip(result[-2], rows)]
        return tuple(result)


def align_positions(module, args, kwargs):
    if kwargs.get("past_key_values") is not None or kwargs.get("position_ids") is not None:
        return
    mask = kwargs.get("attention_mask")
    if mask is not None and mask.ndim == 2:
        kwargs["position_ids"] = (mask.long().cumsum(-1) - 1).masked_fill(mask.eq(0), 1)
        if not getattr(module, "_logged_positions", False):
            print("POSITION_ALIGNED", tuple(mask.shape), flush=True)
            module._logged_positions = True
