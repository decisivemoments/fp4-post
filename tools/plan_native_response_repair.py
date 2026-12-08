"""Select prompt IDs for a fresh FP4 retry after examining their initial answers."""

import argparse
import json
from pathlib import Path

from analyze_native_response_repair import flag_responses, groups_from_file, response_signals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path, help="Initial step-0.jsonl file")
    parser.add_argument("manifest", type=Path, help="Original list of prompt IDs")
    parser.add_argument("output", type=Path, help="Prompt manifest to use for the FP4 retry")
    args = parser.parse_args()

    prompts = json.loads(args.manifest.read_text())
    groups = groups_from_file(args.initial, prompts, 8)
    selected = []
    details = []
    for prompt, rows in groups.items():
        single, context = flag_responses([response_signals(row) for row in rows])
        targets = [index for index, flags in enumerate(single) if flags]
        targets.extend(index for index, flags in enumerate(context) if flags and not single[index])
        if targets:
            selected.append(prompt)
        details.append({"prompt_id": prompt, "correct": sum(row["reward"] for row in rows),
                        "target_slots": targets, "reasons": {str(i): context[i] for i in targets}})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    for path, data in ((args.output, selected), (args.output.with_suffix(".details.json"), details)):
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print(f"Selected {len(selected)}/{len(prompts)} prompts for a fresh FP4 retry")


if __name__ == "__main__":
    main()
