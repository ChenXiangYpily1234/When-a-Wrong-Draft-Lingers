"""Check the distribution, the archived identities and the donor constraints."""

import argparse
import json
from collections import Counter

from k16_16k.protocol import HASHES, MODELS, ROOT, require, sha


def verify():
    sums = ROOT / "SHA256SUMS"
    if sums.exists():
        for line in sums.read_text().splitlines():
            digest, name = line.split("  ", 1)
            p = ROOT / name
            require(
                p.resolve().is_relative_to(ROOT) and p.is_file() and sha(p) == digest,
                "File changed: " + name,
            )
    m = json.loads((ROOT / "FREEZE_MANIFEST.json").read_bytes())
    for name, digest in m["sha256"].items():
        require(sha(ROOT / name) == digest, name)
    require(sha(ROOT / "triplets.json") == HASHES["triplet"], "Different dataset")
    require(
        sha(ROOT / "k16_16k/grader.py") == m["code_sha256"]["../../code/scripts/val/eval/utils.py"],
        "Different grader",
    )
    rows = json.loads((ROOT / "triplets.json").read_bytes())
    require(len(rows) == len({r["id"] for r in rows}) == 825, "Question count")
    require(Counter(r["id"].split("/")[0] for r in rows) == {"MATH": 286, "OB": 539}, "Source mix")
    require(
        Counter(r["level"] for r in rows if r["id"].startswith("MATH/")) == {3: 77, 4: 105, 5: 104},
        "Difficulty mix",
    )
    donors = Counter()
    exact = 0
    for r in rows:
        w = r["wrong_meta"]
        u = r["unrelated_meta"]
        require(w["id"] == r["id"] != u["id"] and u["source"] == w["source"], r["id"])
        require(
            all(r[k].strip() for k in ("problem", "truth", "unrelated", "wrong", "state")), r["id"]
        )
        gaps = [abs(a - b) for a, b in zip(w["tokens"], u["tokens"], strict=True)]
        require(len(gaps) == 3 and max(gaps) <= 5, "Token gap at " + r["id"])
        exact += max(gaps) == 0
        donors[(u["id"], u["source"], u["round"], u["index"])] += 1
    require(exact == 95 and max(donors.values()) <= 2, "Donor usage or exact-match count")
    print(
        "Verified 825 questions, 2,475 views, 39,600 completions per full policy, 95 exact length matches"
    )
    return rows


def reference(rows):
    import numpy as np

    for name in MODELS.values():
        with np.load(ROOT / "reference" / f"{name}.npz", allow_pickle=False) as z:
            require(z["ids"].tolist() == [x["id"] for x in rows], name)
            require(np.array_equal(z["semantic"], z["unrelated"] - z["wrong"]), name)
            fields = ("clean", "unrelated", "wrong", "semantic", "wrong_pass")
            print(name, " ".join(f"{k}={z[k].mean():.2f}" for k in fields))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stats", action="store_true", help="also replay Base scores with NumPy")
    args = p.parse_args()
    rows = verify()
    if args.stats:
        reference(rows)
