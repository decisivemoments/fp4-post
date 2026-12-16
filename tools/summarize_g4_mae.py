"""Summarize each G4 variant on identical tensors. MAE is weighted by element count."""
import json
import sys
from pathlib import Path


def report(tag, rows):
    for metric in ("dy", "dx", "dw"):
        n = metric + "_n"
        count = sum(r[n] for r in rows)
        def avg(key):
            return sum(r[n] * r[key] for r in rows) / count
        direct, mean = [avg(k + "_" + metric) for k in ("direct", "mean")]
        saved = avg("saved_" + metric) if metric != "dy" else 0
        wins = sum(r["mean_" + metric] < r["direct_" + metric] for r in rows)
        print(tag, metric, *(f"{v:.6g}" for v in (avg(metric+"_scale"), saved, direct, mean)),
              f"{100*(mean/direct-1):+.3f}%" if direct else "NA", f"{wins}/{len(rows)}")
    zeros = sum(r["zero_fraction"] * r["dy_n"] for r in rows)
    print(tag, "zero_fraction", f"{zeros/sum(r['dy_n'] for r in rows):.5f}",
          *((f"{sum(r[k+'_zero'] * r['dy_n'] for r in rows)/zeros:.5g}" for k in ("direct","mean")) if zeros else ("NA", "NA")))


root = Path(sys.argv[1])
rows = []
for rank in range(8):
    part = [json.loads(line) for line in (root / f"rank-{rank}.jsonl").read_text().splitlines()]
    assert len(part) == len(set(r["name"] for r in part)) == 42 and all(r["rank"] == rank for r in part)
    rows.extend(part)
print("group metric absBF16 saved direct mean change lower")
report("all", rows)
for branch in ("warmup_linear", "vlinear"):
    report(branch, [r for r in rows if r["name"].endswith(branch)])
for i in (0, 13, 27):
    report(str(i), [r for r in rows if f"layers.{i}." in r["name"]])
for proj in ("q", "k", "v", "o", "gate", "up", "down"):
    report(proj, [r for r in rows if f".{proj}_proj." in r["name"]])
for rank in range(8):
    report(f"rank{rank}", [r for r in rows if r["rank"] == rank])
