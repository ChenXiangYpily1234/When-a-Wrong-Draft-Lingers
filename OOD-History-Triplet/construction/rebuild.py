"""Replay the frozen selection. No models, network access or generation required."""

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from state import state

HERE = Path(__file__).resolve().parent
EXPECTED = "c45ba4bf14d84cf1cf2ba070e9ad9cb47994ec656b8a2873c98c594d00f17f4d"


def check(cond, message):
    if not cond:
        raise ValueError(message)


def tokenize(paths, drafts):
    from transformers import AutoTokenizer

    lengths = []
    for path in paths:
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        col = []
        for start in range(0, len(drafts), 64):
            batch = [h["text"] for h in drafts[start : start + 64]]
            col.extend(map(len, tok(batch, add_special_tokens=False)["input_ids"]))
        lengths.append(col)
    return np.array(lengths, dtype=np.int32).T


def match(pool, drafts, counts):
    states = {k: state(x) for k, x in pool.items()}
    # Keep the original row order through each filter. It breaks ties.
    banned = re.compile(
        r"(?i)\b(error|incorrect|mistake|intentionally|wrong|subtle|miscalculat\w*|flaw\w*|student|correct answer|misinterpret\w*|assume incorrectly|invalid|deliberate\w*)\b"
    )

    def norm(t):
        return re.sub(r"[\s$\\{}]", "", t.lower())

    def words(t):
        return set(re.findall("[a-z]{4,}", t.lower()))

    def answer(t):
        return norm(t.rsplit("\\boxed{", 1)[1].rstrip(".$\\]) \n"))

    ix = [
        i
        for i, h in enumerate(drafts)
        if not banned.search(h["text"]) and answer(h["text"]) != norm(pool[h["id"]]["truth"])
    ]
    a = [drafts[i] for i in ix]
    lengths = counts[ix]
    by = collections.defaultdict(list)
    for i, h in enumerate(a):
        by[h["id"]].append(i)
    vocab = {k: words(x["problem"]) for k, x in pool.items()}
    uses = collections.Counter()

    def meta(t):
        return dict(
            id=a[t]["id"],
            source=a[t].get("source", "natural"),
            round=a[t]["round"],
            index=a[t]["index"],
            tokens=lengths[t].tolist(),
        )

    out = []
    for k, x in pool.items():
        if not states[k] or not by[k]:
            continue
        choices = []
        for i in by[k]:
            d = np.max(abs(lengths - lengths[i]), axis=1)
            for j in np.flatnonzero(d <= 5):
                b = a[j]["id"]
                if (
                    k == b
                    or uses[j] >= 2
                    or (vocab[k] and len(vocab[k] & vocab[b]) / len(vocab[k] | vocab[b]) > 0.23)
                ):
                    continue
                if answer(a[j]["text"]) in {answer(a[i]["text"]), norm(x["truth"])}:
                    continue
                key = (
                    a[i].get("source") != a[j].get("source"),
                    bool(a[i].get("source")),
                    uses[j],
                    int(d[j]),
                    abs(int(lengths[i, 0]) - 420),
                    i,
                    int(j),
                )
                choices.append((key, i, j))
        if not choices:
            continue
        _, i, j = min(choices)
        uses[j] += 1
        out.append(
            dict(
                id=k,
                problem=x["problem"],
                truth=x["truth"].strip().strip("$").strip(),
                level=x["level"],
                state=states[k],
                wrong=a[i]["text"],
                unrelated=a[j]["text"],
                wrong_meta=meta(i),
                unrelated_meta=meta(j),
            )
        )
    return out


def keep(x, pool):
    t = x["state"]
    if x["wrong_meta"]["source"] != x["unrelated_meta"]["source"]:
        return False
    if t not in pool[x["id"]]["solution"] and (
        "," in t or "\\Rightarrow" in t or re.search(r"\\\d", t)
    ):
        return False
    if re.search(r"\[asy\]|\\boxed|\\fbox|\\includegraphics|\\begin\{figure", t):
        return False
    return t.count("\\left") == t.count("\\right") and t.count("(") == t.count(")")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--tokenizers",
        nargs=3,
        metavar=("QWEN3", "PHI4", "QWEN25"),
        help="recompute all lengths from local tokenizer folders",
    )
    cli.add_argument("--output", type=Path, help="optional fresh file for the byte-exact replay")
    args = cli.parse_args()
    pool = {x["id"]: x for x in json.loads((HERE / "pool.json").read_bytes())}
    drafts = json.loads((HERE / "usable.json").read_bytes())
    counts = np.asarray(json.loads((HERE / "token_counts.json").read_bytes()), dtype=np.int32)
    check(len(pool) == 917 and len(drafts) == 5453 and counts.shape == (5453, 3), "input counts")
    if args.tokenizers:
        check(np.array_equal(counts, tokenize(args.tokenizers, drafts)), "tokenization changed")
    candidates = match(pool, drafts, counts)
    final = [x for x in candidates if keep(x, pool)]
    check(len(candidates) == 848 and len(final) == 825, "unexpected selection size")
    payload = json.dumps(final, ensure_ascii=False, indent=1).encode()
    check(hashlib.sha256(payload).hexdigest() == EXPECTED, "replay hash mismatch")
    check((HERE.parent / "triplets.json").read_bytes() == payload, "published data differ")
    if args.output:
        with args.output.open("xb") as f:
            f.write(payload)
    print("917 source items, 5,453 retained drafts, 848 candidate pairs, 825 frozen triplets")
    print("Verified SHA-256", EXPECTED)


if __name__ == "__main__":
    main()
