"""Optional overlap-filter replay from local source exports."""

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq


def norm(s):
    return re.sub(r"[\s$]+", "", unicodedata.normalize("NFKC", s).casefold())


def grams(s):
    w = re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold())
    return set(zip(*(w[i:] for i in range(13))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "math", "olympiad"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    if (
        hashlib.sha256(a.train.read_bytes()).hexdigest()
        != "9f86d51d0dd1960327e3bcd519609d55b04783d26b9fdab88c6dd9acb904fc56"
    ):
        raise ValueError("Unexpected training file")
    exact = set()
    ngrams = set()
    for row in map(json.loads, a.train.read_text().splitlines()):
        exact.add(norm(row["problem"]))
        ngrams.update(grams(row["problem"]))
    if a.math.suffix == ".jsonl":
        math = list(map(json.loads, a.math.read_text().splitlines()))
    else:
        math = json.loads(a.math.read_bytes())
        if isinstance(math, dict):
            math = [v["row"] for v in math["rows"]]
    ol = pq.read_table(a.olympiad).to_pylist()
    if len(math) != 500 or len(ol) != 674 or any(v["question_type"] != "Open-ended" for v in ol):
        raise ValueError("Expected MATH-500 and the English OlympiadBench open-ended math split")
    seen = set()
    out = []

    def add(key, q, truth, solution, level):
        text = norm(q)
        if text in exact or text in seen or not grams(q).isdisjoint(ngrams):
            return
        seen.add(text)
        out.append(dict(id=key, problem=q, truth=truth, level=level, solution=solution))

    for x in math:
        if x["level"] >= 3:
            add("MATH/" + x["unique_id"], x["problem"], x["answer"], x["solution"], x["level"])
    for x in ol:
        add(
            "OB/" + str(x["id"]),
            x["question"],
            x["final_answer"][0],
            x["solution"][0],
            x["difficulty"],
        )
    frozen = json.loads(Path(__file__).with_name("pool.json").read_bytes())
    if out != frozen:
        raise ValueError(f"Mismatch in order, fields or rows. Retained {len(out)}.")
    print("Verified the 917-item pre-matching pool")


if __name__ == "__main__":
    main()
