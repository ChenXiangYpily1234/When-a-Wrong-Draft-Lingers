"""Restore the exact training split from DAPO-Math-17k and released ordered IDs."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
EXPECTED = "9f86d51d0dd1960327e3bcd519609d55b04783d26b9fdab88c6dd9acb904fc56"
SUFFIX = '\n\nRemember to put your answer on its own line after "Answer:".'


def digest(s):
    normalized = re.sub(r"[\s$]+", "", unicodedata.normalize("NFKC", s).casefold())
    return hashlib.sha256(normalized.encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parquet", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "train.jsonl")
    args = p.parse_args()
    ids = (ROOT / "train_ids.txt").read_text().splitlines()
    if len(ids) != len(set(ids)) or len(ids) != 16542:
        raise ValueError("Corrupt training ID list")
    # Membership and order encode the original de-duplication, held-out
    # exclusions, conflicting-answer removal and seed-42 shuffle.
    pool = defaultdict(list)
    for batch in pq.ParquetFile(args.parquet).iter_batches(columns=["prompt", "reward_model"]):
        for row in batch.to_pylist():
            parts = row["prompt"][0]["content"].split("\n\n", 1)
            if len(parts) != 2 or not parts[1].endswith(SUFFIX):
                continue
            problem = parts[1][: -len(SUFFIX)].strip()
            truth = str(row["reward_model"]["ground_truth"]).strip()
            if problem and truth:
                pool[digest(problem)].append((problem, truth))
    rows = []
    for key in ids:
        if len({a for _, a in pool[key]}) != 1:
            raise ValueError(f"Missing or conflicting answer for {key}")
        q, a = pool[key][0]
        rows.append(dict(id="dapo/" + key, problem=q, truth=a))
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    if hashlib.sha256(payload).hexdigest() != EXPECTED:
        raise ValueError("Unexpected source data. Check the DAPO revision and the wrapper.")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("xb") as fp:
        fp.write(payload)
    print("16,542 questions", EXPECTED)


if __name__ == "__main__":
    main()
