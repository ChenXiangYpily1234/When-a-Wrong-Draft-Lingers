"""Frozen full-run production budgets and continuation allocation."""

import math

ROLLOUT_NODES = (3840, 19200, 44112, 88224, 132336)
DATA_SIZE = 16542
ROLLOUT_LIMIT = 132336
COVERAGE = {math.ceil(DATA_SIZE * f): f"orig-{int(100 * f)}pct" for f in (0.25, 0.5, 0.75, 1.0)}


def plan_batch(rollouts, orig, queued, reentry, max_groups, numer=3):
    if not 0 <= orig <= DATA_SIZE or rollouts % 8 or rollouts < 8 * orig:
        raise ValueError("invalid generated or data cursor")
    if rollouts >= ROLLOUT_LIMIT and (not reentry or orig == DATA_SIZE):
        return 0, 0
    node = next((x for x in ROLLOUT_NODES if x > rollouts), None)
    cap = max_groups if node is None else min(max_groups, (node - rollouts) // 8)
    remaining = DATA_SIZE - orig
    for slots in range(cap, 0, -1):
        clean = min(queued, numer * slots // 8) if reentry else 0
        if 0 < slots - clean <= remaining:
            return slots, numer * slots // 8 if reentry else 0
    raise ValueError("the batch cannot advance the unseen Orig stream")


def batch_counts(n_questions, group_limit, used):
    return min(group_limit, n_questions - used)


def allocation(cfg, n, generated, originals, queued):
    """Return (slots, allowance) for the next collection. Counts here are groups."""
    if n < 1 or not 0 <= originals <= min(n, generated):
        raise ValueError("Invalid stream counters")
    if generated >= n and (not cfg["full_coverage"] or originals == n):
        return 0, 0
    numer, limit = cfg["reentry"], cfg["groups"]
    if cfg["milestones"] and n == DATA_SIZE:
        return plan_batch(generated * 8, originals, queued, numer > 0, limit, numer)
    if generated < n:
        limit = min(limit, n - generated)
    for slots in range(limit, 0, -1):
        allowance = numer * slots // 8
        if 0 < slots - min(queued, allowance) <= n - originals:
            return slots, allowance
    raise ValueError("The batch cannot advance the original question stream")
