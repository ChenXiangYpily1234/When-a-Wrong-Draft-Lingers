"""Check the 21 historical Table 1 rows and report the independent 4B recovery separately."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from k16_16k.paired import paired
from k16_16k.protocol import DATASETS, require

HERE = Path(__file__).resolve().parent / "replay"


def unpack(z, name):
    raw = z[name + "_triplet"]
    require(
        raw.shape == (4, 825) and raw.max() <= 16 and np.all(np.isin(raw[3], (0, 16))),
        "Invalid counts",
    )
    require(np.array_equal(raw[2] > 0, raw[3] > 0), "Wrong pass disagrees with successes")
    return raw.astype(float) * 6.25


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--paired",
        action="store_true",
        help="include per-family Wrong contrasts and 20,000 paired resamples",
    )
    args = p.parse_args()
    with (HERE / "table1.csv").open() as f:
        rows = list(csv.reader(f))
    require(len(rows) == 22, "Expected 21 policies")
    results = []
    with np.load(HERE / "counts.npz", allow_pickle=False) as z:
        require(len(set(z["triplet_ids"].tolist())) == 825, "Unexpected IDs")
        ds = z["public_sets"]
        require({k: int((ds == k).sum()) for k in DATASETS} == DATASETS, "Invalid public counts")
        print("HISTORICAL TABLE 1    Clean      U      W    U-W   Pass    Math")
        for family, method, *expected in rows[1:]:
            key = family + "_" + method
            cl, u, w, ps = unpack(z, key).mean(1)
            public = z[key + "_public"].astype(float) * 6.25
            metrics = [public[ds == k].mean() for k in DATASETS]
            average = np.mean(metrics[:4])
            fields = [cl, u, w, u - w, ps, *metrics[:4], average, metrics[4]]
            require(
                len(fields) == len(expected)
                and max(abs(a - float(b)) for a, b in zip(fields, expected)) <= 0.005000001,
                f"Table mismatch {key}",
            )
            marker = "*" if key == "qwen3_MPO" else ""
            print(
                f"{key + marker:20s} {cl:6.2f} {u:6.2f} {w:6.2f} {u - w:6.2f} {ps:6.2f} {average:7.2f}"
            )
        print("231 rounded cells agree. Half-way rounding can differ by one last digit.")
        print(
            "* Historical Qwen3 MPO lacks a reliable per-response adapter binding. See docs/AUDIT.md."
        )
        print("4B RECOVERY          Clean      U      W    U-W   Pass")
        for policy in ("GRPO", "MPO"):
            cl, u, w, ps = unpack(z, "qwen3_recovery_" + policy).mean(1)
            print(f"{policy:20s} {cl:6.2f} {u:6.2f} {w:6.2f} {u - w:6.2f} {ps:6.2f}")
        if args.paired:
            for family in ("phi4", "qwen3", "qwen25", "qwen3_recovery"):
                diff = unpack(z, family + "_MPO")[2] - unpack(z, family + "_GRPO")[2]
                results.append(dict(family=family, **paired(diff)))
    print("MPO screening pairs by training context")
    with (HERE / "screen_pairs.csv").open() as f:
        records = list(csv.DictReader(f))
    for family in ("phi4", "qwen3", "qwen25"):
        part = [r for r in records if r["family"] == family]
        mixed = sum(int(r["mixed_suffix"]) for r in part)
        clean = sum(int(r["reentry"]) for r in part)
        print(
            f"{family:12s} {len(part)} collections, {mixed} mixed, {clean} re-entry, {mixed + clean} total"
        )
    if args.paired:
        print("Wrong contrasts in pp. All p values below are unadjusted.")
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
