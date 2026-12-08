"""Check that a generated response panel matches its manifest and GPU timing records."""

import argparse
import json
from pathlib import Path


def verify(panel, manifest, generations):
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
    print(f"Verified {panel}: {len(prompts)} prompts and {len(rows)} responses")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("generations", type=int)
    args = parser.parse_args()
    verify(args.panel, args.manifest, args.generations)


if __name__ == "__main__":
    main()
