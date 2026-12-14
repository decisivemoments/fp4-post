"""Compare BF16 merged model answers on identical EvalScope items."""
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np


def read(root, arm, task, n):
    scored = {}
    for path in sorted((root/arm/"reviews").glob(f"*/{task}_*.jsonl")):
        for line in path.open():
            r = json.loads(line)
            question = [m["content"] for m in r["messages"] if m["role"] == "user"]
            assert question
            signature = json.dumps([question, r["target"]], sort_keys=True)
            uid = hashlib.sha256(signature.encode()).hexdigest()
            score = r["sample_score"]["score"]
            assert score["status"] == "success"
            val = float(score["value"]["accuracy"])
            assert val in (0., 1.) and uid not in scored
            scored[uid] = (int(val), path.stem[len(task)+1:], r["index"])
    with (root/arm/"accuracy.csv").open() as f:
        overall, = [r for r in csv.DictReader(f) if r["dataset"] == task and r["subset"] == "all"]
    assert len(scored) == int(overall["questions"]) == n
    assert sum(v[0] for v in scored.values()) == float(overall["correct"])
    return scored


def write(path, rows):
    with path.open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(root):
    rng = np.random.default_rng(42)
    paired, report = [], []
    arms = ("amax", "mean64")
    for task, n in (("math_500", 500), ("amc", 134)):
        a, b = [read(root, arm, task, n) for arm in arms]
        assert a.keys() == b.keys()
        for uid in sorted(a):
            assert a[uid][1] == b[uid][1]
            paired.append(dict(task=task, subset=a[uid][1], id_sha256=uid, amax_index=a[uid][2],
                               mean64_index=b[uid][2], amax=a[uid][0], mean64=b[uid][0]))
        x, y = np.array([[a[k][0], b[k][0]] for k in sorted(a)]).T
        low, high = np.quantile(rng.choice(y-x, (20000, n)).mean(1), [.025, .975])
        row = dict(task=task, n=n, amax=x.sum(), mean64=y.sum(), both=(x*y).sum(),
                   only_amax=(x>y).sum(), only_mean64=(y>x).sum(), delta_pp=100*(y-x).mean(),
                   low_pp=100*low, high_pp=100*high)
        print(row)
        report.append(row)
    for arm in arms:
        batches = re.findall(r"batch=(\d+) batch_s=[\d.]+ no_eos=(\d+) width=(\d+)",
                             (root/f"{arm}.log").read_text())
        assert sum(int(t[0]) for t in batches) == 634
        print(arm, batches)
    write(root/"paired.csv", paired)
    write(root/"summary.csv", report)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
