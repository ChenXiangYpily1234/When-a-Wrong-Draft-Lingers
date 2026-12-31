"""Score complete question/view/seed grids. Incomplete, duplicate and mixed runs are rejected."""

import gzip
import json
import tempfile
from contextlib import nullcontext
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from k16_16k.grading import evaluate
from k16_16k.protocol import CAP, DATASETS, VIEWS, arguments, dataset, load, require


def stream(paths, panel, rows, seeds, digest, metadata):
    index = {(dataset(panel, x), x["id"]): i for i, x in enumerate(rows)}
    views = VIEWS[panel]
    seen = set()
    prompts = {}
    for path in paths:
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as f:
            for line in f:
                y = json.loads(line)
                ds = y.get("dataset", dataset(panel, rows[0]) if panel != "public" else None)
                i = index.get((ds, y["id"]))
                require(
                    i is not None
                    and y["view"] in views
                    and type(y["seed"]) is int
                    and y["seed"] in seeds,
                    "Unexpected dataset, question, view or seed",
                )
                key = (i, views.index(y["view"]), y["seed"] - 42)
                require(key not in seen, f"Duplicate key {key}")
                seen.add(key)
                require(
                    y.get("data_sha256", digest) == digest and y.get("panel", panel) == panel,
                    "Data signature mismatch",
                )
                n = y["n"]
                cap = y.get("max_tokens", CAP)
                require(
                    type(n) is int
                    and type(cap) is int
                    and 0 < n <= cap <= CAP
                    and y["stop"] in ("length", "stop")
                    and isinstance(y["text"], str),
                    f"Invalid generation at {key}",
                )
                run = {
                    k: y.get(k)
                    for k in (
                        "family",
                        "adapter",
                        "backend",
                        "model",
                        "checkpoint_sha256",
                        "max_tokens",
                        "paper_settings",
                        "base_id",
                    )
                }
                if not metadata:
                    metadata.update(run)
                require(metadata == run, "Predictions mix policies or decoding settings")
                sig = y.get("prompt_sha256")
                require(prompts.setdefault(key[:2], sig) == sig, "Prompt changes across draws")
                yield key, panel, y, rows[i]
    need = len(rows) * len(views) * len(seeds)
    require(len(seen) == need, f"Expected {need} results, received {len(seen)}")


def score_files(args):
    rows, seeds, digest, full = load(args)
    panel = args.panel
    views = VIEWS[panel]
    shape = (len(rows), len(views), len(seeds))
    metadata = {}
    jobs = stream(args.predictions, panel, rows, seeds, digest, metadata)
    scores = {}
    require(args.workers > 0, "Workers must be positive")
    with get_context("spawn").Pool(args.workers) if args.workers > 1 else nullcontext() as pool:
        it = pool.imap(evaluate, jobs, chunksize=32) if pool else map(evaluate, jobs)
        for idx, flags in it:
            if not scores:
                scores = {
                    k: np.zeros(shape, dtype=np.uint16 if k == "tokens" else bool) for k in flags
                }
            for k, v in flags.items():
                scores[k][idx] = v
    n = len(rows)
    ids = np.array([r["id"] for r in rows])
    ds = np.array([dataset(panel, r) for r in rows])
    summary = dict(
        panel=panel,
        data_sha256=digest,
        questions=n,
        draws=len(seeds),
        count=int(np.prod(shape)),
        full_grid=full,
        paper_settings=bool(full and metadata.get("paper_settings")),
        run=metadata,
    )
    by_view = {}
    for v, view in enumerate(views):
        stats = {
            k: float(a[:, v, :].mean() * (1 if k == "tokens" else 100)) for k, a in scores.items()
        }
        if "correct" in scores:
            stats["pass"] = float(scores["correct"][:, v, :].any(1).mean() * 100)
        by_view[view] = stats
    summary["views"] = by_view
    arrays = dict(
        ids=ids,
        datasets=ds,
        seeds=np.array(list(seeds)),
        views=np.array(views),
        panel=np.array(panel),
        data_sha256=np.array(digest),
        **{"draw_" + k: a for k, a in scores.items()},
    )
    if panel == "triplet":
        correct = scores["correct"]
        for j, v in enumerate(views):
            arrays[v] = correct[:, j].mean(1) * 100
            arrays[v + "_pass"] = correct[:, j].any(1) * 100
        arrays["semantic"] = arrays["unrelated"] - arrays["wrong"]
        arrays["gap_total"] = arrays["clean"] - arrays["wrong"]
        for k in ("prefix", "full"):
            arrays[k] = scores[k][:, 2].mean(1) * 100
        for k in ("fffd", "cap", "boxed"):
            arrays[k] = (scores[k].mean(2) * 100).mean(1)
        mask = ~scores["prefix"][:, 2]
        den = mask.sum(1)
        for k in ("filtered", "paired_filtered"):
            arrays[k] = np.full(n, np.nan)
        valid = den > 0

        def masked(view):
            return ((correct[:, view] & mask).sum(1)[valid] / den[valid]) * 100

        arrays["filtered"][valid] = arrays["unrelated"][valid] - masked(2)
        arrays["paired_filtered"][valid] = masked(1) - masked(2)
        summary["G_sem_pp"] = float(arrays["semantic"].mean())
        summary["G_total_pp"] = float(arrays["gap_total"].mean())
        summary["copy_filter"] = {
            "remaining_questions": int(valid.sum()),
            "removed_draws": int((~mask).sum()),
            "semantic_pp": float(np.nanmean(arrays["filtered"])) if valid.any() else None,
            "paired_pp": float(np.nanmean(arrays["paired_filtered"])) if valid.any() else None,
        }
    elif panel == "updates":
        arrays["kinds"] = np.array([r["kind"] for r in rows])
        arrays["active_new"] = 100 * scores["new"][:, views.index("Active")].mean(1)
        arrays["discarded_new"] = 100 * scores["new"][:, views.index("Discarded")].mean(1)
        arrays["S"] = arrays["active_new"] - arrays["discarded_new"]
        summary["S_pp"] = float(arrays["S"].mean())
        summary["by_kind"] = {}
        for kind in sorted(set(arrays["kinds"])):
            mask = arrays["kinds"] == kind
            summary["by_kind"][kind] = dict(
                n=int(mask.sum()),
                S_pp=float(arrays["S"][mask].mean()),
                views={
                    v: {
                        k: float(scores[k][mask, i].mean() * 100)
                        for k in ("new", "old", "other", "invalid", "ambiguous", "unknown", "cap")
                    }
                    for i, v in enumerate(views)
                },
            )
    else:
        arrays["avg"] = scores["correct"][:, 0].mean(1) * 100
        arrays["passed"] = scores["correct"][:, 0].any(1) * 100
        metrics = {
            str(d): dict(
                n=int((ds == d).sum()),
                avg=float(arrays["avg"][ds == d].mean()),
                passed=float(arrays["passed"][ds == d].mean()),
            )
            for d in sorted(set(ds))
        }
        summary["datasets"] = metrics
        summary["micro"] = float(arrays["avg"].mean())
        summary["macro"] = float(np.mean([s["avg"] for s in metrics.values()]))
        if set(metrics) == set(DATASETS):
            summary["math_avg"] = float(
                np.mean([m["avg"] for k, m in metrics.items() if k != "GPQA-Diamond"])
            )
    return summary, arrays


def main():
    p = arguments(__doc__)
    p.add_argument(
        "predictions", nargs="+", type=Path, help="JSONL or JSONL.gz shards from infer.py"
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", required=True, type=Path, help="new results directory")
    args = p.parse_args()
    require(not args.out.exists(), "Output directory exists")
    summary, arrays = score_files(args)
    text = json.dumps(summary, indent=2, allow_nan=False)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        np.savez_compressed(Path(tmp) / "scores.npz", **arrays)
        (Path(tmp) / "summary.json").write_text(text + "\n")
        Path(tmp).rename(args.out)
    print(text)


if __name__ == "__main__":
    main()
