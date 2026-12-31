"""Train a LoRA policy locally. Use torchrun for synchronous data parallelism."""

import argparse
import json
from pathlib import Path

from mpo.config import BACKBONES, METHODS, ROOT, recipe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", required=True, choices=BACKBONES)
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--protocol", choices=["main", "coverage", "equal", "matched"], default="main")
    p.add_argument("--describe", action="store_true", help="print resolved settings and exit")
    p.add_argument("--model", type=Path, help="base model directory in HF format")
    p.add_argument("--out", type=Path, help="new experiment directory")
    p.add_argument("--data", type=Path, default=ROOT / "data/train.jsonl")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["cuda", "cpu"])
    p.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    p.add_argument("--attention", choices=["flash_attention_2", "sdpa", "eager"], default="sdpa")
    p.add_argument(
        "--rollout-python", type=Path, help="optional Python executable from the vLLM environment"
    )
    p.add_argument("--gpu-memory", type=float, default=0.32, help="vLLM fraction per rank")
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--resume", type=Path, help="verified step directory, use a fresh --out")
    p.add_argument("--limit", type=int, help="restrict the training pool after permutation")
    p.add_argument("--max-collections", type=int, help="absolute stop after this many collections")
    p.add_argument("--allow-custom-data", action="store_true")
    p.add_argument(
        "--allow-custom-model", action="store_true", help="allow another EOS for local HF tests"
    )
    p.add_argument("--lr", type=float)
    p.add_argument("--groups", type=int, help="groups per rollout collection")
    p.add_argument("--update-groups", type=int, help="groups per optimizer update")
    p.add_argument("--micro", type=int, help="responses per scoring/training microbatch")
    p.add_argument("--cap", type=int, help="maximum generated training tokens")
    p.add_argument("--k3-clip", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--layout", choices=["sequential", "balanced"])
    p.add_argument(
        "--reuse-clean-screen",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="B192 historical clean-pair handling, see docs/METHODS.md",
    )
    args = p.parse_args()
    cfg = recipe(
        args.family,
        args.method,
        protocol=args.protocol,
        seed=args.seed,
        groups=args.groups,
        update_groups=args.update_groups,
        micro=args.micro,
        cap=args.cap,
        lr=args.lr,
        k3_clip=args.k3_clip,
        layout=args.layout,
        reuse_clean_screen=args.reuse_clean_screen,
    )
    if args.describe:
        print(json.dumps(cfg, indent=2))
        return
    if not args.model or not args.model.is_dir() or not args.out or args.out.exists():
        p.error("Supply --model and a fresh --out path")
    if args.save_every < 1 or args.max_collections is not None and args.max_collections < 1:
        p.error("Invalid collection count")
    if not args.data.is_file():
        p.error("Missing data. See data/prepare_train.py.")
    if not 0 < args.gpu_memory < 1:
        p.error("Invalid vLLM memory fraction")
    if args.backend == "vllm" and args.allow_custom_model:
        p.error("Use the HF backend for custom models")
    from mpo.training import Team, train

    team = Team(args.device)
    try:
        train(args, cfg, team)
    finally:
        team.close()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    main()
