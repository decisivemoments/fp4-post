"""Audit fixed activation QDQ on the same frozen BF16 inputs, without allocating PPU memory."""
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from Metis.Metis.quant import Cast2NVFp4e2m1BlockNOSR as Q
from Metis.Metis.native_fp4 import condition_fp4_input


def reference(x, peak, dtype):
    # Explicit E2M1 midpoints, ties to the even code. No artificial row.
    block = x.to(dtype).reshape(-1, 16)
    scale = block.abs().amax(-1, keepdim=True) / 6
    unit = peak.to(dtype) / 6
    if dtype == torch.bfloat16:
        scale = scale + 1e-9
        unit = unit + 1e-9
    unit = unit / 448
    normalized = (block.abs() / scale.masked_fill(scale == 0, 1)).float()
    mid = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.])
    idx = torch.bucketize(normalized, mid)
    tie = normalized == mid[idx.clamp_max(6)]
    idx += (idx % 2 == 1) & tie
    level = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])[idx]
    encoded = (scale / unit).to(torch.float8_e4m3fn).to(dtype)
    return (block.sign() * level.to(dtype) * (encoded * unit)).view_as(x).float()


def main():
    model_path = sys.argv[1]
    profiles = torch.load("kall.pt", weights_only=True, map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16,
                                                 local_files_only=True, attn_implementation="sdpa").eval()
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    batch = next(pq.ParquetFile("../train-data/train.parquet").iter_batches(batch_size=2))
    ids = [tok.apply_chat_template(row["prompt"], add_generation_prompt=True)[:128]
           for row in batch.to_pylist()]
    ids = torch.tensor([seq[:min(map(len, ids))] for seq in ids])
    rows = []
    tie_counts = []

    def audit(name, args):
        mean, _, peak = profiles[name]
        peak = peak.bfloat16().reshape(())
        x = args[0].reshape(-1, mean.numel()).bfloat16() - mean.bfloat16()
        anchored = condition_fp4_input(x, peak)
        clipped = x.clamp(-peak, peak)
        assert anchored.abs().max() == peak and torch.equal(anchored[:-1], clipped)
        actual = Q.quantize_dequantize(anchored)[:-1]
        scale = Q.get_scalar(anchored)
        split = Q.rquant(Q.quant(anchored, scale), scale)[:-1]
        assert torch.equal(actual, split) and torch.isfinite(actual).all()
        a = actual.float()
        # Check the exact pre-round magnitude transform in the existing BF16 kernel.
        norm = clipped.view(-1, 16).abs() / (clipped.view(-1, 16).abs().amax(1, keepdim=True) / 6 + 1e-9)
        raw = norm * 2
        mapped = raw - ((raw - 4).relu() / 2 + (raw - 8).relu() / 4)
        exact = raw.float() - ((raw.float() - 4).relu() / 2 + (raw.float() - 8).relu() / 4)
        tie_counts.append(((mapped.round() != exact.round()).sum().item(),
                           ((mapped.round() != exact.round()) & (mapped.frac() == 0.5)).sum().item()))
        rows.append([x.numel(), (x.abs() > peak).sum().item(), clipped.float().square().sum().item(),
                     (a - clipped.float()).square().sum().item()])
        for dtype in (torch.bfloat16, torch.float32):
            ref = reference(clipped, peak, dtype)
            diff = a - ref
            rows[-1].extend([diff.count_nonzero().item(), diff.square().sum().item(),
                             ref.square().sum().item(), (ref - clipped.float()).square().sum().item(),
                             (actual != ref.bfloat16()).sum().item()])
        if len(rows) % 28 == 0:
            print("groups", len(rows), "/112", flush=True)

    for key in profiles:
        model.get_submodule(key).register_forward_pre_hook(lambda mod, args, name=key: audit(name, args))
    with torch.no_grad():
        model(input_ids=ids, use_cache=False, logits_to_keep=1)
    assert len(rows) == len(profiles) == 112
    totals = torch.tensor(rows, dtype=torch.float64).sum(0).tolist()
    n, clipped, energy, err = totals[:4]
    print("tokens", ids.numel(), "values", n, "clipped", clipped,
          "split_qdq_exact", True, "rel_l2_to_clipped", (err/energy)**.5)
    print("mapped_round_changes, at_ties", [sum(v) for v in zip(*tie_counts)])
    for label, off in (("bf16", 4), ("fp32", 9)):
        mismatches, delta, norm, loss, rounded = totals[off:off+5]
        print(label, json.dumps(dict(mismatches=mismatches, bf16_mismatch_rate=rounded/n,
              rel_l2=(delta/norm)**.5, ref_rel_l2_to_clipped=(loss/energy)**.5)))


if __name__ == "__main__":
    main()
