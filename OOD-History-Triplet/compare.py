"""Aligned question-level comparisons. Scores, intervals and signed differences are in percentage points."""

import argparse
import json
from pathlib import Path

import numpy as np
from k16_16k.paired import holm, paired
from k16_16k.protocol import require


def read(path):
    with np.load(path, allow_pickle=False) as z:
        fields = {k: z[k] for k in z.files if not k.startswith("draw_")}
    n = len(fields["ids"])
    require(
        n > 0 and len(set(zip(fields.get("datasets", ["Triplet"] * n), fields["ids"]))) == n,
        "Invalid identifiers",
    )
    return fields


def compare(candidate, control):
    panel = str(control.get("panel", "triplet"))
    require(panel == str(candidate.get("panel", "triplet")), "Incompatible panels")
    require(np.array_equal(candidate["ids"], control["ids"]), "Different question order")
    require(
        np.array_equal(
            candidate.get("seeds", np.arange(42, 58)), control.get("seeds", np.arange(42, 58))
        ),
        "Different draw seeds",
    )
    for key in ("datasets", "data_sha256", "views", "kinds"):
        if key in candidate and key in control:
            require(np.array_equal(candidate[key], control[key]), "Mismatch in " + key)
    metrics = {}
    if panel == "triplet":
        names = ["clean", "unrelated", "wrong", "wrong_pass"]
        metrics["D"] = (control["unrelated"] - control["wrong"]) - (
            candidate["unrelated"] - candidate["wrong"]
        )
    elif panel == "updates":
        names = ["active_new", "discarded_new", "S"]
    else:
        names = ["avg", "passed"]
        for ds in sorted(set(control["datasets"])):
            mask = control["datasets"] == ds
            metrics[str(ds)] = (candidate["avg"] - control["avg"])[mask]
    for name in names:
        metrics[name] = candidate[name].astype(float) - control[name].astype(float)
    for name, v in metrics.items():
        require(v.ndim == 1 and np.isfinite(v).all(), f"Invalid per-question values for {name}")
    return {k: paired(v) for k, v in metrics.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidates", nargs="+", type=Path)
    args = parser.parse_args()
    control = read(args.control)
    results = [
        dict(candidate=str(path), metrics=compare(read(path), control)) for path in args.candidates
    ]
    for name in results[0]["metrics"]:
        holm([item["metrics"][name] for item in results])
    print(
        json.dumps(
            dict(
                control=str(args.control),
                results=results,
                bootstrap=20000,
                seed=42,
                correction="Holm over candidates per metric",
            ),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
