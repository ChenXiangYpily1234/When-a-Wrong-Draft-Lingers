"""Resolve the frozen defaults and explicit experimental overrides."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKBONES = json.loads((ROOT / "configs/backbones.json").read_bytes())
METHODS = json.loads((ROOT / "configs/methods.json").read_bytes())
TRAIN_SHA = "9f86d51d0dd1960327e3bcd519609d55b04783d26b9fdab88c6dd9acb904fc56"


def recipe(family, method, *, seed=42, protocol="main", **overrides):
    cfg = BACKBONES[family].copy()
    arm = METHODS[method]
    comp = arm.get("competitor", False)
    extras = cfg.pop("competitors", {})
    if comp:
        cfg.update(extras)
    cfg["lr"] = cfg.pop("lr_overrides", {}).get(method, cfg["lr"])
    cfg.update(
        family=family,
        method=method,
        seed=seed,
        protocol=protocol,
        g=8,
        cap=2048,
        alpha=64,
        rank=32,
        temperature=0.7,
        top_p=0.95,
        top_k=-1,
        ref_beta=0.01,
        clip_low=0.8,
        clip_high=1.28 if method == "DAPO" else 1.2,
        weight=0.0 if comp else 0.05,
        relative_cap=0.20,
        reentry=0,
        screen="none",
        loss="kl",
        guard="default",
        layout="balanced",
        cross_question=False,
        two_rounds=False,
        competitor=False,
        order="as_saved" if seed == 42 else "reshuffle",
        max_pairs=2,
        k3_clip=True,
        sort_lengths=True,
        schedule="warmup_cosine",
        full_coverage=True,
        milestones=True,
        reuse_clean_screen=False,
    )
    cfg.update(arm)
    if family == "phi4":
        cfg.update(schedule="constant", milestones=False, full_coverage=False)
        # In the historical B192 code the pairer handles Clean before it
        # checks the screen mode. Expose this detail in the run manifest.
        cfg["reuse_clean_screen"] = method in ("MPO", "MPO-PCGrad")
        if protocol == "coverage" and not comp:
            cfg.update(
                milestones=True,
                full_coverage=True,
                prompt="b",
                update_groups=48,
                reuse_clean_screen=False,
            )
    cfg["stop_ids"] = (
        [200020, 199999] if family == "phi4" and cfg["prompt"] == "chat" else [cfg["eos"]]
    )
    if family == "qwen25" and comp:
        cfg.update(milestones=False, schedule="q25_fair" if method == "GRPO" else "constant")
    if family == "qwen3" and method in ("GRPO", "CrossQ", "MPO-0") and protocol == "main":
        cfg.update(k3_clip=False, sort_lengths=False)
    if method == "RISE":
        cfg["ref_beta"] = 0.0
    if protocol == "matched":
        cfg.update(k3_clip=True, sort_lengths=True, reuse_clean_screen=False)
    if protocol == "equal":
        cfg["full_coverage"] = False
    for key, value in overrides.items():
        if value is not None:
            if key not in cfg:
                raise KeyError(key)
            cfg[key] = value
    if (
        cfg["groups"] < 1
        or cfg["update_groups"] < 1
        or cfg["micro"] < 1
        or not 0 < cfg["cap"] <= 2048
    ):
        raise ValueError("Invalid group, microbatch or response size")
    if not 0 < cfg["lr"] < 1 or seed < 0:
        raise ValueError("Invalid learning rate or seed")
    return cfg


def learning_rate(cfg, rollouts, step, total):
    peak = cfg["lr"]
    if cfg["schedule"] == "constant":
        return peak
    if cfg["schedule"] == "q25_fair":
        if step <= 621:
            return peak
        steps = math.ceil(total / cfg["groups"])
        return 5e-6 * (1 + math.cos(math.pi * (step - 622) / max(1, steps - 622))) / 2
    t = min(1.0, rollouts / (total * cfg["g"]))
    if t <= 0.05:
        return peak * t / 0.05
    floor = min(peak, cfg["min_lr"])
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * (t - 0.05) / 0.95))
