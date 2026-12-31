"""Apply a batch-global relative cap before optimizer gradient clipping."""

import math


def combine(rl, screening, weight, relative_cap):
    r, s = float(rl.norm()), float(screening.norm())
    if not math.isfinite(r) or not math.isfinite(s):
        raise FloatingPointError("Nonfinite reduced gradient norm")
    raw = weight * s
    skipped = r <= 1e-12
    scale = 0.0 if skipped else min(1.0, relative_cap * r / (raw + 1e-12))
    cosine = float((rl / r).dot(screening / s)) if r > 1e-12 and s > 0 else None
    aux = scale * raw
    rl.add_(screening, alpha=weight * scale)
    return dict(
        g_rl_norm=r,
        g_s_norm=s,
        g_screen_raw_weighted_norm=raw,
        g_aux_norm=aux,
        screen_to_rl_ratio=aux / r if not skipped else 0.0,
        cos_rl_screen=cosine,
        cap_triggered=bool(raw and not skipped and scale < 1),
        skipped_zero_rl_batch=int(skipped),
        aux_scale=scale,
    )


def combine_original(rl, screening, weight, relative_cap):
    r, s = float(rl.norm()), float(screening.norm())
    if not math.isfinite(r) or not math.isfinite(s):
        raise FloatingPointError("Nonfinite reduced gradient norm")
    raw = weight * s
    skipped = r <= 1e-12
    scale = 0.0 if skipped else min(1.0, relative_cap * r / (raw + 1e-12))
    cosine = float((rl / r).dot(screening / s)) if r > 1e-12 and s > 0 else None
    aux = scale * raw
    total = rl + screening * (weight * scale)
    return total, dict(
        g_rl_norm=r,
        g_s_norm=s,
        g_screen_raw_weighted_norm=raw,
        g_aux_norm=aux,
        screen_to_rl_ratio=aux / r if not skipped else 0.0,
        cos_rl_screen=cosine,
        aux_scale=scale,
        sign_gate_open=None,
        g_aux_applied_norm=aux,
    )


def combine_sign_gate(rl, screening, weight, relative_cap):
    total, stats = combine_original(rl, screening, weight, relative_cap)
    cosine = stats["cos_rl_screen"]
    if cosine is None or cosine <= 0.0:
        total = rl.clone()
        stats.update(
            sign_gate_open=0,
            aux_scale=0.0,
            g_aux_applied_norm=0.0,
            g_aux_norm=0.0,
            screen_to_rl_ratio=0.0,
        )
    else:
        stats.update(sign_gate_open=1, g_aux_applied_norm=stats["g_aux_norm"])
    return total, stats
