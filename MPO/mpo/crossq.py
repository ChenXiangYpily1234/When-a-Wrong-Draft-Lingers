"""Length-matched assignment of failed histories across questions."""

import unicodedata
from dataclasses import replace

import numpy as np

from .prompts import HISTORY, STATE, encode, for_pair


def donor_indices(question_keys, lengths, allowed):
    from scipy.optimize import linear_sum_assignment

    q, length = np.asarray(question_keys), np.asarray(lengths, dtype=float)
    n = len(q)
    if not n:
        return np.empty(0, dtype=int)
    if length.shape != (n,) or np.shape(allowed) != (n, n):
        raise ValueError("Expected n draft lengths and an n by n feasibility mask")
    valid = np.asarray(allowed, dtype=bool) & (q[:, None] != q[None, :])
    cost = (length[:, None] - length[None, :]) ** 2
    skip = 1 + n * cost.max()
    cost[~valid] = np.inf
    _, cols = linear_sum_assignment(np.column_stack((cost, np.full((n, n), skip))))
    return np.where(cols < n, cols, -1)


def permute(slots, tok, style, max_context=6144):
    """Change only the history, matching lengths globally within a collection."""
    rows = []
    for key, question, pair in slots:
        (clean, _), (dirty, _) = for_pair(question["problem"], pair)
        h = dirty["history"]
        norm = "".join(unicodedata.normalize("NFKC", question["problem"]).casefold().split())
        rows.append(
            dict(
                id=question["id"],
                norm=norm,
                history=h,
                problem=question["problem"],
                state=clean["state"],
                n=len(tok.encode(h, add_special_tokens=False)),
            )
        )

    def candidate(i, j):
        target = rows[i]
        return replace(
            slots[i][2],
            noisy=target["problem"] + HISTORY + rows[j]["history"] + STATE + target["state"],
        )

    n = len(slots)
    valid = np.array(
        [[all(r[k] != s[k] for k in ("id", "norm", "history")) for s in rows] for r in rows],
        dtype=bool,
    ).reshape(n, n)
    while True:
        donors = donor_indices([x["id"] for x in rows], [x["n"] for x in rows], valid)
        rejected = []
        for i, j in enumerate(donors):
            if j < 0:
                continue
            p = candidate(i, j)
            _, dirty = for_pair(rows[i]["problem"], p)
            if len(encode(tok, style, *dirty)) + p.stop - p.start > max_context:
                rejected.append((i, j))
        if not rejected:
            break
        for i, j in rejected:
            valid[i, j] = False
    return [(slots[i][0], candidate(i, j)) for i, j in enumerate(donors) if j >= 0]
