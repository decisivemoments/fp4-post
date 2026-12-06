"""Replay identical completion tokens through BF16, QDQ and packed NVFP4."""
import argparse
import csv
import gc
import json
import os
from importlib.metadata import version
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from grpo import MetisArgs, replace_model_with_metis
from Metis.Metis import native_fp4
from Metis.Metis.quant import _nvfp4_nosr_quantize_dequantize


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay(model, tokens, mask, prompt_width, label, captures, *, prefill_first=False):
    position = mask.cumsum(-1).sub(1).masked_fill(~mask.bool(), 1)
    completion = tokens[:, prompt_width:]
    hooks = []
    phase = ["full"]
    if label == "bf16":
        for layer_id in (0, 11, 23):
            layer = model.model.layers[layer_id]
            for name in ("self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj"):
                key = f"{layer_id}.{name}"
                captures[key] = {}

                def capture(module, args, key=key):
                    if "weight" not in captures[key]:
                        captures[key]["weight"] = module.weight[:64].detach().cpu()
                    if phase[0] and phase[0] not in captures[key]:
                        captures[key][phase[0]] = args[0].detach().cpu()

                hooks.append(layer.get_submodule(name).register_forward_pre_hook(capture))

    def recompute_full():
        phase[0] = "full"
        logits = model(input_ids=tokens, attention_mask=mask, position_ids=position, use_cache=False).logits
        return logits[:, prompt_width - 1:-1].float().log_softmax(-1).gather(
            -1, completion.unsqueeze(-1)
        ).squeeze(-1).cpu()

    if not prefill_first:
        full = recompute_full()
    phase[0] = "prefill"
    step = model(input_ids=tokens[:, :prompt_width], attention_mask=mask[:, :prompt_width],
                 position_ids=position[:, :prompt_width], use_cache=True, logits_to_keep=1)
    incremental = []
    for i in range(completion.shape[1]):
        incremental.append(step.logits[:, -1].float().log_softmax(-1).gather(
            -1, completion[:, i:i + 1]
        ).cpu())
        if i + 1 < completion.shape[1]:
            phase[0] = "decode" if i == 0 else None
            stop = prompt_width + i + 1
            step = model(input_ids=tokens[:, stop - 1:stop], attention_mask=mask[:, :stop],
                         position_ids=position[:, stop - 1:stop], past_key_values=step.past_key_values,
                         use_cache=True, logits_to_keep=1)
    if prefill_first:
        del step
        full = recompute_full()
    for hook in hooks:
        hook.remove()
    return full, torch.cat(incremental, dim=1)


def counterfactual(captures, output_dir):
    rows = []
    for layer, capture in captures.items():
        decode = capture["decode"].cuda().flatten(0, 1)
        prefill = capture["prefill"].cuda().flatten(0, 1)
        full = capture["full"].cuda().flatten(0, 1)
        weight = capture["weight"].cuda()
        qdq_weight = _nvfp4_nosr_quantize_dequantize(weight).float()
        packed_weight = native_fp4.pack_fp4_operand(weight)
        for centered in (False, True):
            mean = prefill.float().mean(0).to(prefill.dtype) if centered else torch.zeros_like(decode[0])
            target = decode - mean
            neighborhood = {"decode": target[1:], "prefill": prefill - mean, "full": full - mean}
            anchor = max(matrix.abs().max().item() for matrix in (target, *neighborhood.values()))
            anchor_row = torch.zeros_like(target[:1])
            anchor_row[0, 0] = anchor
            for fixed in (False, True):
                for method in ("qdq", "native_te"):
                    decoded = {}
                    block_scales = {}
                    global_scales = {}
                    codes = {}
                    projected = {}
                    for phase, other_rows in neighborhood.items():
                        matrix = torch.cat((target[:1], other_rows))
                        if fixed:
                            # A common amax anchor isolates the effect of fixing the global scale.
                            matrix = torch.cat((matrix, anchor_row))
                        if method == "native_te":
                            padded = torch.nn.functional.pad(matrix, (0, 0, 0, (-len(matrix)) % 16))
                            quantizer = native_fp4._te_quantizer(matrix.device, False)
                            packed = quantizer(padded)
                            scales = packed._rowwise_scale_inv[0, :matrix.shape[-1] // 16]
                            scales = scales.view(torch.float8_e4m3fn).float()
                            effective = scales * (packed._amax_rowwise.reshape(()) / (6 * 448))
                            codes[phase] = packed._rowwise_data[0, :matrix.shape[-1] // 2].view(torch.uint8)
                            global_scale = (packed._amax_rowwise.reshape(()) / (6 * 448)).item()
                            reconstruction = packed.dequantize(dtype=torch.float32)[0]
                            projected[phase] = native_fp4.fp4_mm(
                                matrix, weight, packed_right=packed_weight
                            )[0].float()
                        else:
                            ideal = matrix.reshape(len(matrix), -1, 16).abs().amax(-1) / 6 + 1e-9
                            scale_unit = ideal.max() / 448
                            global_scale = scale_unit.item()
                            effective = (ideal[0] / scale_unit).to(torch.float8_e4m3fn).to(ideal.dtype)
                            effective = (effective * scale_unit).float()
                            reconstruction = _nvfp4_nosr_quantize_dequantize(matrix)[0].float()
                            projected[phase] = reconstruction @ qdq_weight.t()
                        global_scales[phase] = global_scale
                        block_scales[phase] = effective
                        decoded[phase] = reconstruction
                    for phase in ("prefill", "full"):
                        diff = decoded[phase] - decoded["decode"]
                        denom = target[0].float().norm().clamp_min(1e-12)
                        projection_denom = (target[0].float() @ weight.float().t()).norm().clamp_min(1e-12)
                        rows.append({
                            "layer": layer, "method": method, "shared_prefill_mean": centered,
                            "fixed_global_scale": fixed, "comparison": f"decode_vs_{phase}",
                            "decode_global_scale": global_scales["decode"],
                            "other_global_scale": global_scales[phase],
                            "changed_effective_block_fraction": (block_scales[phase] != block_scales["decode"]).float().mean().item(),
                            "changed_code_byte_fraction": (codes[phase] != codes["decode"]).float().mean().item() if codes else "",
                            "target_relative_l2_change": (diff.norm() / denom).item(),
                            "projection_relative_l2_change": (
                                (projected[phase] - projected["decode"]).norm() / projection_denom
                            ).item(),
                            "decode_relative_l2_error": ((decoded["decode"] - target[0]).norm() / denom).item(),
                        })
                        if fixed:
                            assert global_scales[phase] == global_scales["decode"]
                            assert not torch.count_nonzero(diff)
    write_csv(output_dir / "scale-counterfactual.csv", rows)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("METIS_NATIVE_FP4_QUANTIZER") != "te":
        parser.error("set METIS_NATIVE_FP4_QUANTIZER=te")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    inputs = next(pq.ParquetFile(args.shard).iter_batches(batch_size=8, columns=["prompt"])).column(0).to_pylist()
    prompt = tokenizer.apply_chat_template(inputs, add_generation_prompt=True, tokenize=True,
                                           return_dict=True, return_tensors="pt", padding=True).to("cuda")
    width = prompt.input_ids.shape[1]
    captures = {}
    rows = []
    for method in ("bf16", "qdq", "native_te"):
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                     local_files_only=True).cuda().eval()
        if method == "bf16":
            tokens = model.generate(**prompt, max_new_tokens=48, do_sample=False,
                                    pad_token_id=tokenizer.pad_token_id)
            completion = tokens[:, width:]
            eos = torch.isin(completion, torch.tensor(model.generation_config.eos_token_id, device="cuda"))
            valid = (eos.cumsum(1) - eos.long()) == 0
            mask = torch.cat((prompt.attention_mask, valid.long()), dim=1)
            torch.save({"input_ids": tokens.cpu(), "attention_mask": mask.cpu(), "prompt_width": width,
                        "prompts": inputs, "shard": str(args.shard), "row_ids": list(range(len(inputs)))},
                       args.output / "fixed-trajectory.pt")
        else:
            model = replace_model_with_metis(model, MetisArgs(
                native_fp4=method == "native_te", cache_quantized_weight=True,
                enable_forward_svd=False, enable_activation_svd=False, enable_backward_svd=False,
            )).eval()
        full, incremental = replay(model, tokens, mask, width, method, captures)
        assert torch.isfinite(full).all() and torch.isfinite(incremental).all()
        torch.testing.assert_close(full[:, 0], incremental[:, 0], atol=0.35, rtol=0)
        valid_cpu = valid.cpu()
        diff = (full - incremental).abs()[valid_cpu]
        print(method, "tokens", len(diff), "absolute log-prob P50/P95/P99",
              torch.quantile(diff, torch.tensor([.5, .95, .99])).tolist(), flush=True)
        for example, position in valid_cpu.nonzero().tolist():
            train = full[example, position].item()
            rollout = incremental[example, position].item()
            rows.append(dict(method=method, example=example, completion_position=position,
                             token_id=tokens[example, width + position].item(), full_logp=train,
                             incremental_logp=rollout, logp_gap=train - rollout))
        if method == "bf16":
            torch.save(captures, args.output / "bf16-activations.pt")
        write_csv(args.output / "token-logprobs.csv", rows)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    counterfactual(captures, args.output)
    metadata = dict(model=str(args.model), shard=str(args.shard), torch=torch.__version__,
                    cuda=torch.version.cuda, transformers=version("transformers"),
                    transformer_engine=version("transformer-engine"), gpu=torch.cuda.get_device_name(),
                    capability=torch.cuda.get_device_capability(), attention="model default",
                    max_new_tokens=48, scope="one GPU, eval, same engine, teacher-forced replay",
                    native_quantizer=os.environ["METIS_NATIVE_FP4_QUANTIZER"],
                    cudnn_home=os.environ.get("CUDNN_HOME"))
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
