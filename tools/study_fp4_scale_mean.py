"""Fixed-trajectory NVFP4 scale and activation-mean ablations."""
import argparse
import gc
import json
import os
import random
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from Metis.Metis import native_fp4
from Metis.Metis.quant import _nvfp4_nosr_quantize_dequantize as qdq
from replay_fp4_trajectories import replay, write_csv


PROJECTIONS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
INSPECT = {"q_proj", "o_proj", "gate_proj", "down_proj"}
MODES = {
    "direct": (None, False),
    "fixed": (None, True),
    "local_mean": ("local", False),
    "mean_all": ("all", False),
    "mean_bias16": ("bias16", False),
    "mean_peak16": ("peak16", False),
    "fixed_mean_all": ("all", True),
    "fixed_mean_bias16": ("bias16", True),
    "fixed_mean_peak16": ("peak16", True),
    "peak_bypass16": ("bypass16", False),
    "fixed_peak_bypass16": ("bypass16", True),
    "dynamic_anchor_control": (None, False),
}
NATIVE_MODES = ("direct", "fixed", "mean_all", "mean_bias16", "mean_peak16", "fixed_mean_bias16", "fixed_mean_peak16")
BYPASS_MODES = ("peak_bypass16", "fixed_peak_bypass16")


def layers(model):
    return {name: layer for name, layer in model.named_modules()
            if isinstance(layer, torch.nn.Linear) and name.rsplit(".", 1)[-1] in PROJECTIONS}


def dataset_rows(path, count, seed, count_prefix=None):
    table = pq.read_table(path, columns=["prompt"])
    indices = list(range(len(table)))
    random.Random(seed).shuffle(indices)
    if count_prefix is not None:
        indices = sorted(indices[:2048], key=lambda i: sum(len(m["content"]) for m in table["prompt"][i].as_py()),
                         reverse=True)
        indices = indices[count_prefix:]
    return [(i, table["prompt"][i].as_py()) for i in indices[:count]]


def tech_rows(root, calibration, count, skip=0):
    paths = ("docs/architecture.md", "docs/grpo_diagnostics.md") if calibration else (
        "docs/fp4_grpo_experiments.md", "docs/metis_quantization_optimization.md")
    candidates = []
    for relative in paths:
        text = (root / relative).read_text()
        for paragraph in text.split("\n\n"):
            if 110 <= len(paragraph) <= 1700 and not paragraph.startswith(("#", "|")):
                candidates.append((f"{relative}:{len(candidates)}", [
                    {"role": "user", "content": f"Explain the following technical passage briefly:\n\n{paragraph}"},
                ]))
    random.Random(51).shuffle(candidates)
    if len(candidates) < skip + count:
        raise ValueError(f"Only {len(candidates)} technical examples available")
    return candidates[skip:skip + count]


@torch.no_grad()
def trajectories(model, tok, rows, completion_limit):
    ids, messages = zip(*rows)
    if tok.chat_template:
        inputs = tok.apply_chat_template(list(messages), tokenize=True, add_generation_prompt=True,
                                         padding=True, return_dict=True, return_tensors="pt").to("cuda")
    else:
        texts = ["\n\n".join(m["content"] for m in prompt) + "\n\nAnswer:" for prompt in messages]
        inputs = tok(texts, padding=True, return_tensors="pt").to("cuda")
    width = inputs.input_ids.shape[1]
    tokens = model.generate(**inputs, max_new_tokens=completion_limit, do_sample=False,
                            pad_token_id=tok.pad_token_id, temperature=None, top_p=None, top_k=None)
    eos_ids = model.generation_config.eos_token_id
    completion = tokens[:, width:]
    eos = torch.isin(completion, torch.as_tensor(eos_ids, device="cuda"))
    valid = eos.cumsum(1) == eos.long()
    mask = torch.cat((inputs.attention_mask, valid.long()), 1)
    return dict(tokens=tokens, mask=mask, width=width, valid=valid.cpu(), ids=ids)


def calibration(model, quant_layers, batches, *, extra_widths=()):
    stats = defaultdict(list)
    current = {}

    def forward(batch):
        mask = batch["mask"]
        position = mask.cumsum(-1).sub(1).masked_fill(~mask.bool(), 1)
        model(input_ids=batch["tokens"], attention_mask=mask, position_ids=position,
              use_cache=False, logits_to_keep=1)

    def collect(name):
        def hook(module, args):
            x = args[0].reshape(-1, module.in_features)
            mask = current["mask"].flatten().bool()
            nonpad = x[mask].float()
            stats[name].append((nonpad.sum(0), nonpad.square().sum(0), nonpad.abs().amax(0), nonpad.shape[0]))
        return hook

    hooks = [layer.register_forward_pre_hook(collect(name)) for name, layer in quant_layers.items()]
    for batch in batches:
        current["mask"] = batch["mask"]
        forward(batch)
    for hook in hooks:
        hook.remove()
    profiles = {}
    for name, records in stats.items():
        count = sum(record[3] for record in records)
        mean = (sum(record[0] for record in records) / count).bfloat16()
        rms = (sum(record[1] for record in records) / count).sqrt().clamp_min(1e-12)
        peaks = torch.stack([record[2] for record in records]).amax(0)
        means = {None: torch.zeros_like(mean), "all": mean}
        for key, scores, width in [("bias16", mean.abs(), 16), ("peak16", peaks, 16),
                                   *((f"bias{k}", mean.abs(), k) for k in extra_widths)]:
            keep = scores.topk(width).indices
            means[key] = torch.zeros_like(mean).scatter(0, keep, mean[keep])
        profiles[name] = {"means": means, "rms": rms, "peaks": peaks, "bounds": {},
                          "peak_channels": peaks.topk(16).indices}

    def bounds(name):
        def hook(module, args):
            x = args[0].reshape(-1, module.in_features)
            profile = profiles[name]
            for key, mean in profile["means"].items():
                amax = (x - mean).abs().amax()
                old = profile["bounds"].get(key)
                profile["bounds"][key] = torch.maximum(old, amax) if old is not None else amax
            amax = x.index_fill(-1, profile["peak_channels"], 0).abs().amax()
            old = profile["bounds"].get("bypass16")
            profile["bounds"]["bypass16"] = torch.maximum(old, amax) if old is not None else amax
        return hook

    hooks = [layer.register_forward_pre_hook(bounds(name)) for name, layer in quant_layers.items()]
    for batch in batches:
        forward(batch)
    for hook in hooks:
        hook.remove()
    return profiles


def conditioned(residual, bound, dynamic_anchor=False):
    if bound is None:
        count = residual.shape[0]
        if dynamic_anchor:
            residual = torch.cat((residual, torch.zeros_like(residual[:1])))
        return residual, count
    # Bound the operand explicitly, then force the exact calibrated amax in either backend.
    clipped = torch.minimum(torch.maximum(residual, -bound), bound)
    anchor = torch.cat((bound.reshape(1), torch.zeros_like(residual[0, 1:])))
    return torch.cat((clipped, anchor[None])), residual.shape[0]


def reconstruct(x, backend):
    if backend == "qdq":
        return qdq(x).float()
    return native_fp4.pack_fp4_operand(x, decode=True)[3][:x.shape[0], :x.shape[1]]


class AblationLinear(torch.nn.Module):
    def __init__(self, linear, profile, backend, state):
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias
        self.profile = profile
        self.backend = backend
        self.state = state
        self.in_features = linear.in_features
        self.cached = None
        self.offset = None
        self.bypass_weight = None

    def forward(self, value):
        x = value.reshape(-1, self.in_features)
        key, fixed = MODES[self.state["mode"]]
        if self.cached is None:
            self.cached = (qdq(self.weight) if self.backend == "qdq"
                           else native_fp4.pack_fp4_operand(self.weight, decode=True))
        bypass = self.profile["peak_channels"] if key == "bypass16" else None
        mean = x.float().mean(0).to(x.dtype) if key == "local" else self.profile["means"].get(key)
        bound = self.profile["bounds"][key] if fixed else None
        residual = x if mean is None else x - mean
        if bypass is not None:
            residual = x.index_fill(-1, bypass, 0)
        if fixed:
            self.state["clipped"].append((residual.abs() > bound).sum())
            self.state["elements"] += residual.numel()
        residual, rows = conditioned(residual, bound, self.state["mode"] == "dynamic_anchor_control")
        if self.backend == "qdq":
            projection = F.linear(qdq(residual), self.cached)[:rows]
        else:
            projection = native_fp4.fp4_mm(residual, self.weight, packed_right=self.cached)[:rows]
        if mean is not None:
            cached_key = self.state["mode"]
            if key == "local" or self.offset is None or self.offset[0] != cached_key:
                weight = (self.cached.float() if self.backend == "qdq" else
                          self.cached[3][:self.weight.shape[0], :self.weight.shape[1]])
                correction = weight @ mean.float()
                if key != "local":
                    self.offset = (cached_key, correction)
            else:
                correction = self.offset[1]
            projection = (projection.float() + correction).to(value.dtype)
        if bypass is not None:
            if self.bypass_weight is None:
                weight = self.cached if self.backend == "qdq" else self.cached[3][:self.weight.shape[0]]
                self.bypass_weight = weight.index_select(-1, bypass).float()
            correction = F.linear(x.index_select(-1, bypass).float(), self.bypass_weight)
            projection = (projection.float() + correction).to(value.dtype)
        if self.bias is not None:
            projection = projection + self.bias
        return projection.reshape(*value.shape[:-1], self.weight.shape[0])


def inspect_inputs(model, selected, profile, batch, label, token_ids, modes, *, backends=("qdq", "native")):
    captures = defaultdict(dict)
    phase = ["full"]
    width = batch["width"]
    decode_index = [0]

    def progress(module, args, kwargs):
        length = kwargs["input_ids"].shape[1]
        if length == batch["tokens"].shape[1]:
            phase[0] = "full"
        elif length == width:
            phase[0] = "prefill"
        else:
            decode_index[0] += 1
            phase[0] = f"decode{decode_index[0]}"

    def collect(name):
        def hook(module, args):
            if phase[0] in {"full", "prefill", "decode1", "decode8", "decode16", "decode24"}:
                captures[name][phase[0]] = args[0].detach()
        return hook

    hooks = [model.register_forward_pre_hook(progress, with_kwargs=True)]
    hooks += [layer.register_forward_pre_hook(collect(name)) for name, layer in selected.items()]
    logps = replay(model, batch["tokens"], batch["mask"], width, "study", {})
    for hook in hooks:
        hook.remove()

    attribution = []
    errors = []
    for name, phases in captures.items():
        layer_profile = profile[name]
        bias16 = layer_profile["means"]["bias16"]
        peak16 = layer_profile["means"]["peak16"]
        for current, x3 in phases.items():
            if current == "full" or current == "prefill":
                cols = slice(0, x3.shape[1])
            else:
                pos = width + int(current.removeprefix("decode")) - 1
                cols = slice(pos, pos + 1)
            x = x3.flatten(0, 1)
            mask = batch["mask"][:, cols].flatten().bool()
            ids = batch["tokens"][:, cols].flatten()
            abs_x = x.abs()
            peak_by_channel = abs_x.amax(0)
            top = peak_by_channel.topk(2)
            peak, channel = top.values[0].item(), top.indices[0].item()
            row = abs_x[:, channel].argmax().item()
            token_id = ids[row].item()
            token_pos = row % x3.shape[1] if current in ("full", "prefill") else pos
            mean = layer_profile["means"]["all"]
            signed = x[row, channel].item()
            valid_peak = abs_x[mask].amax().item() if mask.any() else 0.0
            attribution.append(dict(domain=label, layer=name, phase=current, peak=peak,
                                    peak_nonpad=valid_peak, same_channel_fraction=(abs_x[:, channel] >= peak * .8).float().mean().item(),
                                    peak_without_channel=top.values[1].item(), peak_channel=channel,
                                    peak_sample=batch["ids"][row // x3.shape[1]], token_position=token_pos,
                                    token_id=token_id, is_padding=not mask[row].item(), is_special=token_id in token_ids,
                                    is_prompt=token_pos < width, signed_peak=signed, calibration_mean=mean[channel].item(),
                                    calibration_peak=layer_profile["peaks"][channel].item(),
                                    mean_over_rms=(mean[channel].abs() / layer_profile["rms"][channel]).item(),
                                    in_bias16=bool(bias16[channel]), in_peak16=bool(peak16[channel]),
                                    peak_after_mean_all=(x - mean).abs().amax().item(),
                                    peak_after_mean_bias16=(x - bias16).abs().amax().item(),
                                    peak_after_mean_peak16=(x - peak16).abs().amax().item()))
            if not mask.any():
                continue
            valid_x = x[mask].float()
            denom = valid_x.square().sum().clamp_min(1e-12)
            for mode in modes:
                key, fixed = MODES[mode]
                offset = x.float().mean(0).to(x.dtype) if key == "local" else layer_profile["means"].get(key)
                bound = layer_profile["bounds"][key] if fixed else None
                bypass = layer_profile["peak_channels"] if key == "bypass16" else None
                residual = x if offset is None else x - offset
                bypass_values = x.index_select(-1, bypass) if bypass is not None else None
                if bypass is not None:
                    residual = x.index_fill(-1, bypass, 0)
                residual, rows = conditioned(residual, bound, mode == "dynamic_anchor_control")
                for backend in backends:
                    restored = reconstruct(residual, backend)[:rows]
                    center = restored if offset is None else restored + offset.float()
                    if bypass is not None:
                        center = center.index_copy(-1, bypass, bypass_values.float())
                    error = ((center[mask] - valid_x).square().sum() / denom).sqrt().item()
                    zeros = (restored[mask] == 0).float().mean().item()
                    errors.append(dict(domain=label, layer=name, phase=current, backend=backend, mode=mode,
                                       relative_l2=error, residual_zero_fraction=zeros, rows=int(mask.sum())))
    return logps, attribution, errors


def quantiles(x):
    return torch.quantile(x, torch.tensor([.5, .95, .99])).tolist()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", type=Path, help="DeepMath shard directory for fresh prompt selection.")
    parser.add_argument("--prompts-from", type=Path,
                        help="Reuse archived calibration and held-out prompts with the selected replay mode.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--count", default=12, type=int)
    parser.add_argument("--tokens", default=32, type=int)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--bypass-only", action="store_true")
    group.add_argument("--shape-control-only", action="store_true")
    group.add_argument("--validation", action="store_true",
                       help="Use disjoint shards and technical paragraphs, with the original calibration budget.")
    group.add_argument("--calibration-only", action="store_true",
                       help="Write profiles for GRPO without running the frozen held-out matrix.")
    group.add_argument("--trajectories-from", type=Path,
                       help="Generate replay tokens on the exact held-out prompts in a prior replay-inputs file.")
    args = parser.parse_args()
    if args.trajectories_from is None:
        if args.data is None and args.prompts_from is None:
            parser.error("--data is required unless an archived prompt file is supplied")
        if os.environ.get("METIS_NATIVE_FP4_QUANTIZER") != "te":
            parser.error("set METIS_NATIVE_FP4_QUANTIZER=te")
    elif args.prompts_from is not None:
        parser.error("--prompts-from and --trajectories-from cannot be combined")

    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(42)
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                local_files_only=True).cuda().eval()
    if args.trajectories_from is not None:
        template = torch.load(args.trajectories_from, map_location="cpu", weights_only=True)
        heldout_rows = template["heldout"]
        samples = {domain: trajectories(model, tok, rows, args.tokens) for domain, rows in heldout_rows.items()}
        path = args.output / "replay-inputs.pt"
        torch.save({"model": str(args.model), "heldout": heldout_rows, "samples": samples}, path)
        print(f"Saved replay tokens for {sum(len(rows) for rows in heldout_rows.values())} prompts to {path}", flush=True)
        return
    source_root = Path(__file__).resolve().parents[1]
    calibration_count = 12 if args.validation else args.count
    prompt_template = (torch.load(args.prompts_from, map_location="cpu", weights_only=True)
                       if args.prompts_from is not None else None)
    calibration_rows = prompt_template["calibration"] if prompt_template is not None else [
        dataset_rows(args.data / "train-00000-of-00010.parquet", calibration_count, 42),
        tech_rows(source_root, True, calibration_count),
    ]
    if args.calibration_only:
        calibration_samples = [trajectories(model, tok, rows, args.tokens) for rows in calibration_rows]
        profiles = calibration(model, layers(model), calibration_samples)
        path = args.output / "replay-inputs.pt"
        torch.save({"model": str(args.model), "calibration": calibration_rows, "profiles": profiles}, path)
        print(f"Saved calibration for {len(profiles)} projections to {path}", flush=True)
        return
    math_shard, long_shard = (3, 4) if args.validation else (1, 2)
    heldout_rows = prompt_template["heldout"] if prompt_template is not None else {
        "deepmath": dataset_rows(args.data / f"train-{math_shard:05d}-of-00010.parquet", args.count, 21),
        "deepmath_long": dataset_rows(args.data / f"train-{long_shard:05d}-of-00010.parquet", args.count, 14, 8),
        "technical": tech_rows(source_root, False, args.count, skip=12 if args.validation else 0),
    }
    samples = {domain: trajectories(model, tok, rows, args.tokens) for domain, rows in heldout_rows.items()}
    calibration_samples = [trajectories(model, tok, rows, 32 if args.validation else args.tokens)
                           for rows in calibration_rows]
    originals = layers(model)
    profile = calibration(model, originals, calibration_samples)
    selected_layers = {0, model.config.num_hidden_layers // 2, model.config.num_hidden_layers - 1}
    inspected = {name: module for name, module in originals.items()
                 if int(name.split(".")[2]) in selected_layers and name.rsplit(".", 1)[-1] in INSPECT}
    torch.save({"model": str(args.model), "calibration": calibration_rows, "heldout": heldout_rows,
                "profiles": profile, "samples": samples}, args.output / "replay-inputs.pt")

    results = []
    attribution, errors, references = [], [], {}
    qdq_modes = BYPASS_MODES if args.bypass_only else tuple(
        mode for mode in MODES if mode not in (*BYPASS_MODES, "dynamic_anchor_control"))
    native_modes = BYPASS_MODES if args.bypass_only else NATIVE_MODES
    if args.validation:
        qdq_modes = native_modes = ("direct", "fixed", "mean_all", "mean_bias16",
                                    "fixed_mean_bias16", "fixed_peak_bypass16")
    if args.shape_control_only:
        qdq_modes = native_modes = ("dynamic_anchor_control",)
    for domain, sample in samples.items():
        ref, attr, error = inspect_inputs(model, inspected, profile, sample, domain, set(tok.all_special_ids), qdq_modes)
        references[domain] = ref
        attribution.extend(attr)
        errors.extend(error)
    write_csv(args.output / "amax-sources.csv", attribution)
    write_csv(args.output / "reconstruction.csv", errors)

    for backend, modes in (("bf16", ("direct",)), ("qdq", qdq_modes), ("native", native_modes)):
        state = {}
        if backend != "bf16":
            for name, layer in originals.items():
                model.set_submodule(name, AblationLinear(layer, profile[name], backend, state))
        for mode in modes:
            for domain, sample in samples.items():
                state.update(mode=mode, clipped=[], elements=0)
                ref_full, ref_decode = references[domain]
                if backend == "bf16":
                    full, decode = ref_full, ref_decode
                else:
                    full, decode = replay(model, sample["tokens"], sample["mask"], sample["width"], "study", {})
                valid = sample["valid"]
                gap = (full - decode).abs()[valid]
                decode_error = (decode - ref_decode).abs()[valid]
                full_error = (full - ref_full).abs()[valid]
                assert gap.isfinite().all() and decode_error.isfinite().all() and full_error.isfinite().all()
                p50, p95, p99 = quantiles(gap)
                clips = int(torch.stack(state["clipped"]).sum()) if state["clipped"] else 0
                row = dict(domain=domain, backend=backend, mode=mode, tokens=len(gap),
                           prompts=valid.shape[0], prompt_width=sample["width"],
                           mismatch_p50=p50, mismatch_p95=p95, mismatch_p99=p99,
                           mismatch_max=gap.max().item(), near_exact_fraction=(gap < 1e-5).float().mean().item(),
                           decode_bf16_mae=decode_error.mean().item(),
                           full_bf16_mae=full_error.mean().item(),
                           clip_fraction=clips / state["elements"] if state["elements"] else 0.0)
                results.append(row)
                write_csv(args.output / "logprob-summary.csv", results)
                print(json.dumps(row), flush=True)
        for name, layer in originals.items():
            model.set_submodule(name, layer)
        gc.collect()
        torch.cuda.empty_cache()
    (args.output / "completed.json").write_text(json.dumps({
        "model": str(args.model), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "count_per_domain": args.count, "max_new_tokens": args.tokens, "modes": qdq_modes,
        "validation": args.validation, "calibration_count_per_domain": calibration_count,
        "native_modes": native_modes, "calibration_domains": ["deepmath", "technical"],
        "templates": "checkpoint chat template or plain completion",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
