"""Check that a generated response panel matches its manifest and GPU timing records."""

import argparse
import json
from math import isfinite
from pathlib import Path


def verify(panel, manifest, generations, token_distributions=False):
    prompts = json.loads(manifest.read_text())
    with (panel / "step-0.jsonl").open() as handle:
        rows = [json.loads(line) for line in handle]
    with (panel / "step-0.batches.jsonl").open() as handle:
        batches = [json.loads(line) for line in handle]
    expected = [(prompt, index) for prompt in prompts for index in range(generations)]
    if [(row["prompt_id"], row["generation"]) for row in rows] != expected:
        raise ValueError(f"{panel}: prompt order or generation count differs from {manifest}")
    if any(row["length"] != len(row["token_ids"]) for row in rows):
        raise ValueError(f"{panel}: a response has an inconsistent token count")
    if sum(row["length"] for row in rows) != sum(row["generated_tokens"] for row in batches):
        raise ValueError(f"{panel}: response token total differs from GPU timing records")
    if sum(row["prompts"] for row in batches) != len(prompts):
        raise ValueError(f"{panel}: prompt total differs from GPU timing records")
    if token_distributions:
        for row in rows:
            logprobs, entropies = row["sampled_token_logprobs"], row["token_entropy_nats"]
            if len(logprobs) != row["length"] or len(entropies) != row["length"]:
                raise ValueError(f"{panel}: token statistics do not align with response tokens")
            if any(not isfinite(value) or value > 1e-6 for value in logprobs) or any(
                not isfinite(value) or value < -1e-6 for value in entropies
            ):
                raise ValueError(f"{panel}: invalid probability or entropy")
    print(f"Verified {panel}: {len(prompts)} prompts and {len(rows)} responses")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("generations", type=int)
    parser.add_argument("--token-distributions", action="store_true")
    args = parser.parse_args()
    verify(args.panel, args.manifest, args.generations, args.token_distributions)


if __name__ == "__main__":
    main()
