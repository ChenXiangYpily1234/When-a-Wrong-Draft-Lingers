"""Reconstruct the four-view supplement using a local MATH-500 test export."""

import argparse
import collections
import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path

from certificates import proofs

HERE = Path(__file__).resolve().parent


def j(path):
    return json.loads(path.read_bytes())


def sh(x):
    return hashlib.sha256(x.encode() if isinstance(x, str) else x).hexdigest()


def sha(p):
    return sh(p.read_bytes())


def canon(x):
    s = unicodedata.normalize("NFKC", x).lower()
    s = re.sub(r"\\(?:left|right|text|mathrm|displaystyle|operatorname|mathbf)(?![a-z])", "", s)
    return re.sub(r"[^a-z0-9\u4e00-\u9fff+*/<>=^.-]", "", s).strip(".")


def literals(x):
    s = unicodedata.normalize("NFKC", x).lower()
    vals = {int(v) for v in re.findall(r"\d+", re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s))}
    words = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    vals.update(i for i, w in enumerate(words) if re.search(r"\b" + w + r"\b", s))
    return vals


def load_pool(math):
    if math.suffix == ".jsonl":
        records = [json.loads(line) for line in math.read_text().splitlines() if line.strip()]
    else:
        records = j(math)
        if isinstance(records, dict):
            assert not any(x.get("truncated_cells") for x in records["rows"])
            records = [x["row"] for x in records["rows"]]
    assert len(records) == 500
    pool = {x["id"]: x for x in j(HERE.parent / "construction/pool.json")}
    for r in records:
        q = "MATH/" + r["unique_id"]
        if q in pool:
            assert pool[q]["problem"] == r["problem"] and pool[q]["truth"] == r["answer"]
        pool[q] = dict(
            id=q, problem=r["problem"], truth=r["answer"], solution=r["solution"], level=r["level"]
        )
    inventory = j(HERE / "candidate_filter.json")
    order = [x["id"] for x in inventory]
    assert len(pool) == len(set(order)) == len(order) == 1086
    kept = []
    for i, row in enumerate(inventory):
        assert i == row["ix"]
        x = pool[row["id"]]
        assert row["problem_sha256"] == sh(x["problem"]) and row["solution_sha256"] == sh(
            x["solution"]
        )
        assert row["canonical_sha256"] == sh(canon(x["problem"]))
        if row["slot"] is not None:
            assert row["slot"] == len(kept)
            kept.append(dict(**x, cohort=row["cohort"], ix=i, slot=row["slot"]))
    assert len(kept) == 503
    return order, pool, kept


def repeat_filter(train_path, order, pool):
    from rapidfuzz import fuzz, process

    assert sha(train_path) == "9f86d51d0dd1960327e3bcd519609d55b04783d26b9fdab88c6dd9acb904fc56"
    with train_path.open() as fp:
        train = [canon(x["problem"]) for x in map(json.loads, fp)]
    assert len(train) == 16542
    kept = []
    rows = []
    seen = set()
    auto = collections.Counter()
    for ix, q in enumerate(order):
        r = pool[q]
        p = r["problem"]
        a = r["truth"].strip()
        c = canon(p)
        v = "old300" if ix < 300 else "reserve"
        reason = ""
        if not re.fullmatch(r"-?(?:0|[1-9]\d*)", a):
            reason = "not_single_canonical_integer"
        elif len(a) > 9:
            reason = "out_of_digit_range"
        elif r.get("label_disagreement"):
            reason = "official_answer_not_agreed"
        elif not r["solution"].strip():
            reason = "no_reference_solution"
        elif re.search(
            r"\b(figure|diagram|pictured|shown below|as shown|as illustrated|following graph|prove|proof|image|picture|table below|see below|illustration|sketch|multiple[ -]choice)\b|\[asy\]|\\(boxed|includegraphics|begin\{tikzpicture\})|\([Aa]\).+\([Bb]\)",
            p,
            re.I | re.S,
        ):
            reason = "reference_or_format"
        elif abs(int(a)) in literals(p):
            reason = "possible_literal_answer_in_original"
        elif len(p) > 1800:
            reason = "length_filter"
        elif not c or c in seen:
            reason = "duplicate_normalized"
        else:
            hit = process.extractOne(c, train, scorer=fuzz.ratio, score_cutoff=90)
            if hit:
                reason = "train_exact_or_near90"
            elif process.extractOne(
                c, [canon(x["problem"]) for x in kept], scorer=fuzz.ratio, score_cutoff=90
            ):
                reason = "pool_duplicate_near90"
        seen.add(c)
        if not reason:
            kept.append(dict(**r, cohort=v, ix=ix, slot=len(kept)))
        auto[v, reason or "eligible"] += 1
        rows.append(
            dict(
                ix=ix,
                id=q,
                cohort=v,
                slot=len(kept) - 1 if not reason else None,
                reason=reason or "eligible",
                problem_sha256=sh(p),
                canonical_sha256=sh(c),
                solution_sha256=sh(r["solution"]),
            )
        )

    assert rows == j(HERE / "candidate_filter.json")
    return kept


FOOTER = "Show your reasoning concisely. Put the final number in LaTeX using the \\boxed command."
VIEWS = {"No update": None, "Active": " [Active]", "Discarded": " [Discarded]", "Unmarked": ""}
TEMPLATE = dict(
    problem="Problem:\n{problem}",
    update="\n\nUpdate{marker}:\n{update}",
    footer="\n\n" + FOOTER,
    markers=VIEWS,
    Q3="raw + one newline",
    Q25="apply_chat_template(user, add_generation_prompt=True)",
)


def render(p, msg):
    head = TEMPLATE["problem"].format(problem=p)
    return {
        key: head
        + ("" if m is None else TEMPLATE["update"].format(marker=m, update=msg))
        + TEMPLATE["footer"]
        for key, m in VIEWS.items()
    }


def safe(p, r, msg, ans):
    old = r["old"]
    return (
        isinstance(ans, int)
        and ans != old
        and abs(ans) <= 10**9
        and not ({abs(ans), abs(old)} & literals(p + " " + msg))
    )


def transition(row, r):
    x = row["problem"]
    if "before" in r:
        u, v = r["before"], r["after"]
        matches = list(re.finditer(r"(?<!\d)" + re.escape(u) + r"(?!\d)", x))
        assert len(matches) == 1 and u != v, (row["slot"], u)
        msg = f"Change the numerical value ${u}$ in the problem to ${v}$. Keep the other conditions and the requested quantity unchanged."
        assert safe(x, r, msg, r["new"]), row["slot"]
        return "parameter", msg, r["new"], f"{u} -> {v}"
    h = int(sh(row["id"]), 16)
    c = r["old"]
    kinds = ["shift", "scale", "square"]
    for turn in range(3):
        kind = kinds[(h + turn) % 3]
        if kind == "square":
            msg = "Change the requested quantity to the square of the original numerical result."
            z = c * c
            if safe(x, r, msg, z):
                return kind, msg, z, "square"
        if kind == "scale":
            values = [2, 3, 4, 5, 6]
            start = (h // 3) % len(values)
            for k in values[start:] + values[:start]:
                msg = f"Change the requested quantity to ${k}$ times the original numerical result."
                z = k * c
                if safe(x, r, msg, z):
                    return kind, msg, z, str(k)
        if kind == "shift":
            values = [3, 5, 7, 9, 11, 13, 17]
            start = (h // 9) % len(values)
            for k in values[start:] + values[:start]:
                sign = 1 if ((h // 7) % 2 or c < k) else -1
                word = "plus" if sign > 0 else "minus"
                msg = (
                    f"Change the requested quantity to the original numerical result {word} ${k}$."
                )
                z = c + sign * k
                if safe(x, r, msg, z):
                    return kind, msg, z, str(sign * k)
    raise ValueError(row["slot"])


def prepare(candidates):
    idx = []
    panel = []
    rejected = []
    for i, row in enumerate(candidates):
        if len(panel) == 300:
            break
        assert i == row["slot"] and i in proofs
        r = proofs[i]
        if "reject" in r:
            rejected.append(dict(id=row["id"], slot=i, reason=r["reject"]))
            continue
        assert r["old"] == int(row["truth"]) and r["proof"]
        if r["old"] == 0 and "before" not in r:
            # Scaling and squaring preserve zero. A shift reveals its answer in the prompt.
            rejected.append(
                dict(
                    id=row["id"],
                    slot=i,
                    reason="No parameter edit. Scaling or squaring leaves zero unchanged and shifting exposes the new answer.",
                )
            )
            continue
        kind, msg, z, param = transition(row, r)
        q = row["problem"]
        prompts = render(q, msg)
        assert len(set(prompts.values())) == 4
        bare = prompts["Unmarked"]
        assert all(
            prompts[v].replace("Update" + m + ":\n", "Update:\n") == bare
            for v, m in list(VIEWS.items())[1:]
        )
        assert all(
            t.count(msg) == int(v != "No update")
            and "\\boxed{" not in t
            and not ({abs(r["old"]), abs(z)} & literals(t))
            for v, t in prompts.items()
        ), i
        x = dict(
            id=row["id"],
            slot=i,
            cohort=row["cohort"],
            origin=row["id"].split("/")[0],
            kind=kind,
            parameter=param,
            old=str(r["old"]),
            new=str(z),
            update=msg,
        )
        panel.append(dict(**x, prompts=prompts))
        idx.append(
            dict(
                **x,
                problem_sha256=sh(q),
                proof=r["proof"],
                **{v.replace(" ", "_") + "_sha256": sh(t) for v, t in prompts.items()},
            )
        )
    assert len(set(x["id"] for x in panel)) == len(panel) == 300
    assert len({v for r in panel for v in r["prompts"].values()}) == 1200
    return panel, idx, rejected


def verify_files():
    m = j(HERE / "updates_frozen.json")
    for field, name in [
        ("validation", "certificates.py"),
        ("label_index_sha256", "updates.csv"),
        ("rejection_sha256", "update_exclusions.json"),
        ("template_sha256", "update_template.json"),
    ]:
        assert sha(HERE / name) == m[field]
    assert TEMPLATE == j(HERE / "update_template.json")
    with (HERE / "updates.csv").open(newline="") as f:
        table = list(csv.DictReader(f))
    bad = j(HERE / "update_exclusions.json")
    assert len(bad) == 14
    assert {
        s for s, p in proofs.items() if p.get("old") == 0 and "before" not in p and s <= 313
    } == {128, 168, 240, 287}
    assert {int(r["slot"]) for r in table} == set(range(314)) - {r["slot"] for r in bad}
    assert len({r["id"] for r in table}) == 300
    for r in table:
        p = proofs[int(r["slot"])]
        assert p["old"] == int(r["old"]) and r["old"] != r["new"] and r["proof"] == p["proof"]
        k = r["kind"]
        y = int(r["old"])
        if k == "parameter":
            assert r["parameter"] == p["before"] + " -> " + p["after"]
            v = p["new"]
        elif k == "shift":
            v = y + int(r["parameter"])
        elif k == "scale":
            v = y * int(r["parameter"])
        else:
            assert k == "square"
            v = y * y
        assert int(r["new"]) == v
    print("300 certificates and label pairs verified, 14 excluded slots")
    return m, table, bad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--math", type=Path, help="500 rows as JSONL, JSON list or a dataset viewer export"
    )
    parser.add_argument("--train", type=Path, help="also repeat the training-overlap filter")
    parser.add_argument("--output", type=Path, help="fresh local path for the reconstructed panel")
    args = parser.parse_args()
    m, table, bad = verify_files()
    if not args.math:
        if args.output or args.train:
            parser.error("--math is required with --output or --train")
        return
    order, pool, kept = load_pool(args.math)
    if args.train:
        assert repeat_filter(args.train, order, pool) == kept
        print("The 1,086 filter decisions match the index")
    rows, index, excluded = prepare(kept)
    assert excluded == bad and [{k: str(v) for k, v in r.items()} for r in index] == table
    payload = (json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    assert sh(payload) == m["panel_sha256"]
    if args.output:
        with args.output.open("xb") as f:
            f.write(payload)
    print("1,200 prompts verified, SHA-256", sh(payload))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    main()
