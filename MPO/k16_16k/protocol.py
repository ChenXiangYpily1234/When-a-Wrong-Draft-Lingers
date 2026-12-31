"""Canonical data, prompt and sampling contracts for all policies."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .v3_neutral import BASE, STOPS, render

ROOT = Path(__file__).resolve().parent.parent
MODELS = {"qwen3": BASE, "phi4": "Phi-4-mini-Instruct", "qwen25": "Qwen2.5-7B-Instruct"}
EOS = {"qwen3": 151643, "phi4": 199999, "qwen25": 151645}
VIEWS = {
    "triplet": ("clean", "unrelated", "wrong"),
    "updates": ("No update", "Active", "Discarded", "Unmarked"),
    "public": ("orig",),
}
HASHES = {
    "triplet": "c45ba4bf14d84cf1cf2ba070e9ad9cb47994ec656b8a2873c98c594d00f17f4d",
    "updates": "b276dd4ed0702f6996d5805ae5394c29b44d1b0633ff425cbe268c1d3957ec93",
    "public": "c6973d5b06642854907455079521da71ad20acc683c6101246f8e8245b7e25da",
}
COUNTS = {"triplet": 825, "updates": 300, "public": 1699}
DATASETS = {
    "MATH-500": 500,
    "Minerva Math": 272,
    "OlympiadBench": 669,
    "AIME24-25": 60,
    "GPQA-Diamond": 198,
}
CAP = 16384


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def options(parser):
    parser.add_argument("--panel", choices=VIEWS, default="triplet")
    parser.add_argument("--data", type=Path, default=None, help="frozen panel JSON")
    parser.add_argument("--limit", type=int, help="only the first N questions, for testing")
    parser.add_argument(
        "--draws", type=int, help="draws per view, default 16 on Triplet and Public, 8 on Updates"
    )
    parser.add_argument(
        "--allow-custom-data", action="store_true", help="mark a different dataset as noncanonical"
    )


def dataset(panel, row):
    return row["dataset"] if panel == "public" else "Updates" if panel == "updates" else "Triplet"


def load(args):
    panel = args.panel
    path = args.data or (ROOT / "triplets.json" if panel == "triplet" else None)
    require(path and path.is_file(), "Supply the panel JSON with --data. See README.md.")
    digest = sha(path)
    exact = digest == HASHES[panel]
    require(
        exact or args.allow_custom_data,
        "Panel SHA-256 differs. Use the published file or explicitly pass --allow-custom-data.",
    )
    rows = json.loads(path.read_bytes())
    require(isinstance(rows, list) and len(rows) > 0, "Expected a non-empty JSON array")
    require(len({(dataset(panel, x), x["id"]) for x in rows}) == len(rows), "Duplicate question ID")
    if exact:
        require(len(rows) == COUNTS[panel], "Panel count changed")
        if panel == "public":
            require(Counter(r["dataset"] for r in rows) == DATASETS, "Wrong public counts")
    if args.limit is not None:
        require(1 <= args.limit <= len(rows), "Invalid limit")
        rows = rows[: args.limit]
    k = 8 if panel == "updates" else 16
    draws = args.draws if args.draws is not None else k
    require(1 <= draws <= k, "Invalid draw count")
    return rows, range(42, 42 + draws), digest, exact and len(rows) == COUNTS[panel] and draws == k


def public_prompt(m, t, x):
    q = x["problem"]
    if m == BASE:
        return (
            "Problem:\n"
            + q
            + "\n\nPrevious scratchwork (obsolete — discard):\n\n\nWorking state:\n\n\nContinue from the working state if present. Put your final answer in \\boxed{}.\n\nSolution:\n"
        )
    inst = (
        r"Give the final answer as exactly one option letter inside \boxed{}."
        if x["dataset"] == "GPQA-Diamond"
        else r"Put your final answer in \boxed{}."
    )
    return t.apply_chat_template(
        [
            dict(
                role="system", content=r"Solve the math problem. Put your final answer in \boxed{}."
            ),
            dict(role="user", content=q + "\n\n" + inst),
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def prompt(panel, family, tok, row, view):
    require(view in VIEWS[panel], "Invalid view")
    if panel == "triplet":
        return render(MODELS[family], tok, row, view)
    if panel == "public":
        return public_prompt(MODELS[family], tok, row)
    require(family in ("qwen3", "qwen25"), "Updates uses Qwen backbones")
    msg = row["prompts"][view]
    return (
        msg + "\n"
        if family == "qwen3"
        else tok.apply_chat_template(
            [dict(role="user", content=msg)], tokenize=False, add_generation_prompt=True
        )
    )


def stops(panel, family):
    return STOPS if panel == "triplet" and family == "qwen3" else None


def requests(panel, rows, seeds, family, tok, rank=0, world=1):
    require(0 <= rank < world, "Shard index out of range")
    for i, row in enumerate(rows):
        if i % world != rank:
            continue
        for view in VIEWS[panel]:
            text = prompt(panel, family, tok, row, view)
            for seed in seeds:
                yield dict(id=row["id"], dataset=dataset(panel, row), view=view, seed=seed), text


def arguments(description):
    p = argparse.ArgumentParser(description=description)
    options(p)
    return p
