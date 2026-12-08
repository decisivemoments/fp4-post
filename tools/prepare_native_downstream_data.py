"""Materialize the pinned thesis benchmark splits as EvalScope local data."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


SOURCES = {
    "aime24": ("math-ai/aime24", "83a7f387baaa524a8bda0022eac0541582297103",
               {"default_test": "test-00000-of-00001.parquet"}),
    "aime25": ("math-ai/aime25", "563bb8404243c5f09de6ec262f2db674fe5bce9b",
               {"default_test": "test.jsonl"}),
    "amc": ("scottgeng00/amc_22-24", "48a9e433890a9049eaa677bc2119768ebbdb3e1f",
            {f"amc{year}": f"data/amc{year}-00000-of-00001.parquet" for year in (22, 23, 24)}),
    "math_500": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
                 {"default_test": "test.jsonl"}),
    "gpqa_diamond": ("Wanfq/gpqa", "03ff68d77f7a4103ae2bf72fb099d358f6308b65",
                     {"default_train": "gpqa_diamond.csv"}),
}


def stage(root, task):
    repo, revision, files = SOURCES[task]
    target = root / ("amc-ref-v2" if task == "amc" else task)
    target.mkdir(parents=True, exist_ok=True)
    file_metadata = {}
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1,
                                                                status_forcelist=(429, 500, 502, 503, 504))))
        for subset, filename in files.items():
            url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{quote(filename)}?download=true"
            response = session.get(url, timeout=(15, 45))
            response.raise_for_status()
            if filename.endswith(".parquet"):
                rows = pq.read_table(BytesIO(response.content)).to_pylist()
            elif filename.endswith(".csv"):
                rows = list(csv.DictReader(response.content.decode("utf-8-sig").splitlines(keepends=True)))
            else:
                rows = [json.loads(line) for line in response.content.decode().split("\n") if line.strip()]
            if task in ("aime24", "aime25", "amc"):
                for row in rows:
                    for key in ("answer", "solution"):
                        if isinstance(row.get(key), (int, float)):
                            row[key] = str(row[key])
            file_metadata[filename] = {"rows": len(rows), "sha256": sha256(response.content).hexdigest()}
            if task == "amc" and subset == "amc24":
                problem_url = "https://artofproblemsolving.com/wiki/index.php/2024_AMC_12B_Problems/Problem_15"
                invalid_answer = r"\log_2 \frac{3}{\sqrt{7}}}"
                [record] = [row for row in rows if row["url"] == problem_url and row["answer"] == invalid_answer]
                record["answer"] = invalid_answer[:-1]
                file_metadata[filename]["reference_correction"] = {
                    "problem": problem_url, "source": invalid_answer, "corrected": record["answer"],
                }
            with (target / f"{subset}.jsonl").open("w") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if task == "amc":
        configs = [{"config_name": "default", "data_files": [
            {"split": subset, "path": f"{subset}.jsonl"} for subset in files
        ]}]
    else:
        configs = []
        for name in files:
            subset, split = name.rsplit("_", 1)
            configs.append({"config_name": subset, "data_files": [{"split": split, "path": f"{name}.jsonl"}]})
    (target / "README.md").write_text(f"---\nconfigs: {json.dumps(configs)}\n---\n")
    print(task, {name: data["rows"] for name, data in file_metadata.items()}, flush=True)
    return task, {"args": {"dataset_id": str(target)}, "repo": repo, "revision": revision, "files": file_metadata}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with ThreadPoolExecutor() as executor:
        manifest = dict(executor.map(lambda task: stage(args.output, task), SOURCES))
    temporary = args.output / "manifest.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(args.output / "manifest.json")


if __name__ == "__main__":
    main()
