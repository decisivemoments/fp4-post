"""Native NVFP4 direct-weight replay with offline, width-specific residual bounds."""
import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from time import monotonic

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from study_fp4_scale_mean import (
    MODES, INSPECT, AblationLinear, calibration, inspect_inputs, layers,
    replay, trajectories, write_csv,
)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("model")
    args = p.parse_args()
    assert os.environ["METIS_NATIVE_FP4_QUANTIZER"] == "te"
    torch.manual_seed(42)
    start = monotonic()
    out = args.root / args.model
    out.mkdir(exist_ok=True)
    def log(message):
        print(datetime.now().isoformat(timespec="seconds"), args.model,
              f"{monotonic()-start:.1f}s", message, flush=True)

    base = Path("outputs/grpo")
    template = base / "scale-mean-study-2026-12-05.14RFE5/validation/Qwen3-0.6B-Base/replay-inputs.pt"
    new = args.model == "Qwen3-0.6B"
    if new:
        source = template
    elif args.model == "Qwen2.5-Math-1.5B":
        source = base / "nvfp4-prefill-fixed-2026-12-07.WrNwnX/trajectories" / args.model / "replay-inputs.pt"
    else:
        source, = base.glob(f"scale-mean-study-*/validation/{args.model}/replay-inputs.pt")
    log(str(source))
    saved = torch.load(source, weights_only=True, map_location="cpu")
    path = Path(saved["model"]).with_name(args.model) if new else Path(saved["model"])
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True).cuda().eval()
    prompts = saved.get("calibration") or torch.load(template, weights_only=True, map_location="cpu")["calibration"]
    batches = [trajectories(model, tok, rows, 32) for rows in prompts]
    orig = layers(model)
    profile = calibration(model, orig, batches, extra_widths=(8, 32, 64, 128))
    if "profiles" in saved and not new:
        old = saved["profiles"]
        diff = sum(not torch.equal(v[k][key].cpu(), old[name][k][key])
                   for name, v in profile.items() for k in ("means", "bounds") for key in (None, "bias16"))
        log(f"archived K0/K16 profile tensors differing: {diff}")
    samples = saved["samples"]
    if new:
        samples = {d: trajectories(model, tok, rows, 64) for d, rows in saved["heldout"].items()}
        torch.save(samples, out / "samples.pt")
    for sample in samples.values():
        for k in ("tokens", "mask"):
            sample[k] = sample[k].cuda()
        sample["valid"] = sample["valid"].cpu()
    torch.save(profile, out / "profiles.pt")
    modes = ["direct", "fixed"] + [f"bias{k}" for k in (16, 32, 64, 8, 128)] + ["all"]
    for key in modes[2:]:
        MODES[key] = (key, True)
    energy = []
    for name, layer in profile.items():
        if name.rsplit(".", 1)[-1] not in INSPECT:
            continue
        den = layer["means"]["all"].float().square().sum().clamp_min(1e-30)
        for mode in modes[1:]:
            key = MODES[mode][0]
            energy.append(dict(layer=name, mode=mode, bound=layer["bounds"][key].item(),
                               energy=(layer["means"][key].float().square().sum()/den).item()))
    write_csv(out/"energy.csv", energy)
    inspect = {n: v for n, v in orig.items() if n.rsplit(".", 1)[-1] in INSPECT and
               int(n.split(".")[2]) in (0, model.config.num_hidden_layers//2, model.config.num_hidden_layers-1)}
    refs, errors = {}, []
    for d, sample in samples.items():
        refs[d], _, e = inspect_inputs(model, inspect, profile, sample, d, set(tok.all_special_ids),
                                       modes, backends=("native",))
        errors.extend(e)
        log("reference " + d)
    write_csv(out/"reconstruction.csv", errors)
    state = {}
    for n, v in orig.items():
        model.set_submodule(n, AblationLinear(v, profile[n], "native", state))
    results = []
    total = len(samples)*len(modes)
    t = monotonic()
    for mode in modes:
        for d, sample in samples.items():
            state.update(mode=mode, clipped=[], elements=0)
            f, g = replay(model, sample["tokens"], sample["mask"], sample["width"], "study", {})
            mask = sample["valid"]
            gap = (f-g)[mask].abs()
            assert torch.isfinite(gap).all()
            count = int(torch.stack(state["clipped"]).sum()) if state["clipped"] else 0
            results.append(dict(model=args.model, domain=d, mode=mode, tokens=gap.numel(),
                                full=(f-refs[d][0])[mask].abs().mean().item(),
                                decode=(g-refs[d][1])[mask].abs().mean().item(),
                                different=int((gap!=0).sum()), maximum=gap.max().item(),
                                outside=int(((f-g)[mask].exp().sub(1).abs()>.2).sum()),
                                clipped=count, elements=state["elements"]))
            write_csv(out/"logprobs.csv", results)
            eta = (monotonic()-t)*(total-len(results))/len(results)
            log(f"{mode} {d} {len(results)}/{total} ETA={eta:.1f}s")
    (out/"done.json").write_text(json.dumps(dict(seconds=monotonic()-start, source=str(source), model=str(path))))


if __name__ == "__main__":
    main()
