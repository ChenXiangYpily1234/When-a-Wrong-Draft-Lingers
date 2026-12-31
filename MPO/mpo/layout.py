"""Keep the original rollout order. Only change membership of PPO minibatches."""

from collections import Counter


def divide(keys, views, size, order):
    if not keys or len(views) != len(keys) or len(set(keys)) != len(keys):
        raise ValueError("Expected unique, nonempty rollout groups")
    if set(views) - {"problem", "clean"} or size < 1:
        raise ValueError("Unexpected context or size")
    if order == "sequential":
        return [keys[i : i + size] for i in range(0, len(keys), size)]
    if order != "balanced":
        raise ValueError(order)
    clean = [k for k, v in zip(keys, views) if v == "clean"]
    original = [k for k, v in zip(keys, views) if v == "problem"]
    n = len(keys)
    out = []
    a = b = 0
    for start in range(0, n, size):
        end = min(start + size, n)
        # Largest cumulative remainder, including the short terminal minibatch.
        ce = (2 * end * len(clean) + n) // (2 * n)
        oe = end - ce
        out.append(clean[a:ce] + original[b:oe])
        a, b = ce, oe
    assert Counter(k for batch in out for k in batch) == Counter(keys)
    assert [len(batch) for batch in out] == [min(size, n - i) for i in range(0, n, size)]
    return out


def screen_enabled(view, mix, mode):
    # The generic pairer handles clean re-entry *before* checking mixed_suffix.
    # Explicitly guard it so A2/A3 re-entry contributes to RL only.
    if mode == "mixed_suffix":
        return view == "problem" and mix == "mixed"
    if mode != "all_groups":
        raise ValueError(mode)
    return True
