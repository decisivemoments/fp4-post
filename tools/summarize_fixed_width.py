"""Aggregate completed models only. Run from the repository root."""
import argparse
import csv
from pathlib import Path
from statistics import median, quantiles


MODES = ("direct", "fixed", "bias8", "bias16", "bias32", "bias64", "bias128", "all")
PHASES = ("full", "prefill", "decode")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def describe(group, rows, energies, reconstruction):
    refs = {(r["model"], r["domain"], r["mode"]): r for r in rows}
    assert len(refs) == len(rows)
    for mode in MODES:
        sub = [r for r in rows if r["mode"] == mode]
        assert len(sub) * len(MODES) == len(rows)
        result = dict(group=group, mode=mode, pairs=len(sub))
        for k in ("tokens", "different", "outside", "clipped", "elements"):
            result[k] = sum(int(r[k]) for r in sub)
        result["max_gap"] = max(float(r["maximum"]) for r in sub)
        result["clip_ppm"] = 1e6 * result["clipped"] / result["elements"] if result["elements"] else ""
        for metric in ("decode", "full"):
            for baseline in ("direct", "fixed"):
                ratios = [float(r[metric]) / float(refs[r["model"], r["domain"], baseline][metric]) for r in sub]
                result[f"{metric}_over_{baseline}"] = median(ratios)
                result[f"{metric}_wins_vs_{baseline}"] = sum(x < 1 for x in ratios)
        for phase in PHASES:
            rel = [v for (model, domain, m, p), v in reconstruction.items() if m == mode and p == phase]
            assert len(rel) == len(sub)
            result[f"{phase}_recon_over_fixed"] = median(rel)
        energy = [float(r["energy"]) for r in energies if r["mode"] == mode]
        result["energy_median"] = median(energy) if energy else ""
        result["energy_p25"] = quantiles(energy, n=4)[0] if energy else ""
        result["energy_p75"] = quantiles(energy, n=4)[2] if energy else ""
        yield result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    old = {(r["model"], r["domain"], r["mode"]): r for r in
           read(Path("docs/results/fp4_scale_mean_logprobs.csv"))
           if r["study"] == "validation" and r["backend"] == "native"}
    rows, energies, reconstruction, matches = [], [], {}, []
    models = [p.parent.name for p in sorted(args.root.glob("*/done.json"))]
    assert models, "No completed model"
    for model in models:
        folder = args.root/model
        log = read(folder/"logprobs.csv")
        assert len(log) == 24
        for r in log:
            assert r["model"] == model
            ref = old.get((model, r["domain"], {"bias16": "fixed_mean_bias16"}.get(r["mode"], r["mode"])))
            if ref:
                assert r["tokens"] == ref["tokens"]
                matches.extend(abs(float(r[k]) - float(ref[k+"_bf16_mae"])) for k in ("full", "decode"))
        rows.extend(log)
        energies.extend(dict(model=model, **r) for r in read(folder/"energy.csv"))
        errors = read(folder/"reconstruction.csv")
        base = {(r["domain"], r["layer"], r["phase"]): float(r["relative_l2"])
                for r in errors if r["mode"] == "fixed"}
        grouped = {}
        for r in errors:
            key = r["domain"], r["layer"], r["phase"]
            phase = "decode" if r["phase"].startswith("decode") else r["phase"]
            grouped.setdefault((model, r["domain"], r["mode"], phase), []).append(
                float(r["relative_l2"])/base[key])
        reconstruction.update({k: median(v) for k, v in grouped.items()})
    print("Archived MAEs checked:", len(matches), "max difference:", max(matches, default=None))
    summary = []
    groups = {m: [m] for m in models}
    if len(models) == 7:
        groups["original_six"] = [m for m in models if m != "Qwen3-0.6B"]
    groups["pooled"] = models
    for name, subset in groups.items():
        summary.extend(describe(name, [r for r in rows if r["model"] in subset],
                                [r for r in energies if r["model"] in subset],
                                {k: v for k, v in reconstruction.items() if k[0] in subset}))
    write(args.output/"fixed_width_summary.csv", summary)
    write(args.output/"fixed_width_domains.csv", rows)


if __name__ == "__main__":
    main()
