"""Archived validator stages. The later expression also permits a closing parenthesis."""

import collections
import re

from k16_16k.grader import extract_answer
from k16_16k.grading import grade


def repeated(s):
    s = "".join(s.split())
    for t in (s, s[-768:]):
        if len(t) < 160:
            continue
        g = collections.Counter(t[j : j + 12] for j in range(len(t) - 11))
        if (
            len(g) < 0.50 * (len(t) - 11)
            or max(g.values()) >= 8
            or re.search(r"(.{12,120})\1\1", t)
        ):
            return True
    return False


def initial(h, a):
    t = h["text"]
    if (
        h["stop"] != "stop"
        or not 65 <= h["n"] < 1536
        or repeated(t)
        or "\ufffd" in t
        or t.count("\\boxed{") != 1
    ):
        return False
    b = extract_answer(t)
    if (
        not b
        or len(b) > 120
        or not re.search(r"\\boxed\{.+\}\s*[.\s$\\\]]*$", t, re.S)
        or not re.search(r"[=<>+*/^-]", t)
    ):
        return False
    return grade(t, a) is False


def accepted(h, a):
    t = h["text"]
    if (
        h["stop"] != "stop"
        or not 65 <= h["n"] < 1536
        or repeated(t)
        or "\ufffd" in t
        or t.count("\\boxed{") != 1
    ):
        return False
    b = extract_answer(t)
    if (
        not b
        or len(b) > 120
        or not re.search(r"\\boxed\{.+\}\s*[.\s$\\\])]*$", t, re.S)
        or not re.search(r"[=<>+*/^-]", t)
    ):
        return False
    return grade(t, a) is False
