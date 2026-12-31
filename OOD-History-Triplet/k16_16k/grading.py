"""Boxed-answer scoring. Use the archived grader in an isolated, trusted environment."""

import re
import signal

from .grader import extract_answer, grade_answer_verl


def timeout(*args):
    raise TimeoutError


def grade(text, truth):
    prev = signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, 2)
    try:
        return bool(grade_answer_verl(text, str(truth)))
    except Exception:
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prev)


def evaluate(job):
    key, panel, y, row = job
    text = y["text"]
    answer = extract_answer(text)
    box = bool(answer and answer.strip())
    result = {
        "boxed": box,
        "cap": y["stop"] == "length" or y["n"] == y.get("max_tokens", 16384),
        "fffd": "\ufffd" in text[:-5],
        "tokens": y["n"],
    }
    if panel == "updates":
        before, after = (
            (grade(text, row["old"]), grade(text, row["new"])) if box else (False, False)
        )
        result.update(
            new=bool(after and not before),
            old=bool(before and not after),
            other=box and not before and not after,
            invalid=not box,
            ambiguous=bool(before and after),
            unknown=before is None or after is None,
        )
    else:
        targets = (row.get("answers") if panel == "public" else None) or [row["truth"]]
        if len(targets) > 1:
            target = ",".join(map(str, targets))
            targets = [target, "\\left(" + target + "\\right)"]
        flags = [grade(text, t) for t in targets] if answer else [False]
        result.update(correct=any(flags), unknown=any(f is None for f in flags))
        if panel == "triplet":
            h = re.sub(r"\s+", " ", row["wrong"]).strip()
            response = re.sub(r"\s+", " ", text).strip()
            result.update(full=h in response, prefix=h[:200] in response)
    return key, result
