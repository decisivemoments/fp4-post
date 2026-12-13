"""Export existing QAD text-log metrics as TensorBoard events."""

import argparse
import re
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pattern = re.compile(
        r"\[epoch \d+ \| step (\d+)/(\d+)\]\s+loss=(\S+)\s+lr=(\S+)\s+"
        r"supervised_tokens_this_run=(\d+)\s+elapsed_s=(\d+(?:\.\d+)?)"
    )
    rows = {int(match[0]): match for match in pattern.findall(args.log.read_text(errors="replace"))}
    if not rows:
        raise ValueError(f"No QAD progress rows in {args.log}")

    with SummaryWriter(str(args.output)) as writer:
        for step, (_, total, loss, lr, tokens, seconds) in sorted(rows.items()):
            elapsed = float(seconds)
            writer.add_scalar("train/loss", float(loss), step)
            writer.add_scalar("train/learning_rate", float(lr), step)
            writer.add_scalar("train/supervised_tokens_this_run", int(tokens), step)
            writer.add_scalar("time/elapsed_seconds", elapsed, step)
            writer.add_scalar("time/eta_seconds", elapsed * (int(total) - step) / step, step)
        writer.add_text("provenance/source", f"Reconstructed from {args.log.name}; precision follows text log.")
    print(f"Wrote {len(rows)} steps through step {max(rows)} to {args.output}")


if __name__ == "__main__":
    main()
