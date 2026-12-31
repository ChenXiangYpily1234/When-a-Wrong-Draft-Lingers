"""Optional reconstruction of the five external single-turn evaluation sets."""

import argparse
import ast
import csv
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq


def norm(s):
    return re.sub(r"[\s$]+", "", unicodedata.normalize("NFKC", s).casefold())


def rows(path):
    return pq.read_table(path).to_pylist()


def prompt(raw):
    text = raw["prompt"][-1]["content"]
    return re.split(r"\s*Please reason step by step, and put your final answer", text, maxsplit=1)[
        0
    ].strip()


def prepare_public():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "bench", "data", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    train = args.train
    BENCH = args.bench
    if (
        hashlib.sha256(train.read_bytes()).hexdigest()
        != "9f86d51d0dd1960327e3bcd519609d55b04783d26b9fdab88c6dd9acb904fc56"
    ):
        raise ValueError("Unexpected training file")
    training = {norm(json.loads(x)["problem"]) for x in train.open()}
    assert len(training) == 16542
    panels = {}
    for name, files in [
        ("MATH-500", ["MATH-500"]),
        ("AIME24-25", ["AIME24", "AIME25"]),
    ]:
        panels[name] = [
            dict(
                id=f"{f}/{i}",
                problem=prompt(x),
                truth=str(x["reward_model"]["ground_truth"]),
            )
            for f in files
            for i, x in enumerate(rows(BENCH / f / "test.parquet"))
        ]
    panels["Minerva Math"] = [
        dict(
            id=str(x["idx"]),
            problem=x["problem"],
            truth=x["solution"],
            category=x["type"],
            reference_solution=x["solution"],
        )
        for x in rows(args.data / "minerva.parquet")
    ]
    panels["OlympiadBench"] = [
        dict(
            id=str(x["id"]),
            problem=x["question"],
            answers=ast.literal_eval(x["final_answer"])
            if isinstance(x["final_answer"], str)
            else list(x["final_answer"]),
        )
        for x in rows(args.data / "olympiad.parquet")
    ]
    panels["GPQA-Diamond"] = []
    with (args.data / "gpqa_diamond.csv").open() as f:
        for x in csv.DictReader(f):
            options = [(True, x["Correct Answer"])] + [
                (False, x[f"Incorrect Answer {i}"]) for i in range(1, 4)
            ]
            random.Random("42/" + x["Record ID"]).shuffle(options)
            letters = "ABCD"
            truth = next(letters[i] for i, (correct, _) in enumerate(options) if correct)
            question = x["Question"]
            problem = (
                question
                + "\n\n"
                + "\n".join(
                    f"{letter}. {answer}"
                    for letter, (_, answer) in zip(letters, options, strict=True)
                )
            )
            panels["GPQA-Diamond"].append(
                dict(
                    id=x["Record ID"],
                    problem=problem,
                    truth=truth,
                    match_problem=question,
                )
            )
    counts = {
        "MATH-500": 500,
        "Minerva Math": 272,
        "OlympiadBench": 674,
        "AIME24-25": 60,
        "GPQA-Diamond": 198,
    }
    final = []
    for name, items in panels.items():
        assert len(items) == counts[name] == len({x["id"] for x in items}), name
        kept = [
            dict(row, dataset=name, view="orig")
            for row in items
            if norm(row.get("match_problem", row["problem"])) not in training
        ]

        final.extend(kept)
        print(name, len(kept))
    payload = json.dumps(final, ensure_ascii=False).encode()
    if (
        hashlib.sha256(payload).hexdigest()
        != "c6973d5b06642854907455079521da71ad20acc683c6101246f8e8245b7e25da"
    ):
        raise ValueError("Public input revision or order mismatch")
    with args.out.open("xb") as fp:
        fp.write(payload)
    print("Verified 1,699 public questions")


if __name__ == "__main__":
    prepare_public()
