"""Find token-exact, balanced reasoning prefixes without final answers."""

import re

from .prompts import BOUNDARY, DELIMITER, FINAL

ENV = re.compile(r"\\(begin|end)\{([^{}]+)\}")
EQUATION_END = re.compile(r"\\end\{(?:equation|align|aligned|gather|multline)\*?\}")


def balanced(text):
    stack = []
    closers = {"{": "}", r"\[": r"\]", r"\(": r"\)"}
    for match in re.finditer(f"{ENV.pattern}|{DELIMITER.pattern}", text):
        token = match.group()
        if match[1] == "begin":
            stack.append(r"\end{" + match[2] + "}")
        elif stack and stack[-1] == token:
            stack.pop()
        elif token in closers:
            stack.append(closers[token])
        elif token in ("$", "$$"):
            if any(mark in ("$", "$$", r"\]", r"\)") for mark in stack):
                return False
            stack.append(token)
        elif match[1] == "end" or token in closers.values():
            return False
    return not stack


def boundaries(tokenizer, ids, text, limit, minimum, maximum):
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True).offset_mapping
    ends = {end: i for i, (_, end) in enumerate(offsets, 1)}
    for match in re.finditer(f"{BOUNDARY.pattern}|{EQUATION_END.pattern}", text):
        end = match.end()
        guess = ends.get(end)
        if end > limit or guess is None or not minimum - 4 <= guess <= maximum + 4:
            continue
        expected = text[:end]
        if not balanced(expected):
            continue
        for i in range(max(1, minimum, guess - 4), min(len(ids), maximum, guess + 4) + 1):
            if (
                tokenizer.decode(
                    ids[:i], skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                == expected
            ):
                yield i, expected.strip()
                break


def correct_state(tokenizer, ids, text):
    import math

    n = len(tokenizer.encode(text, add_special_tokens=False))
    final = FINAL.search(text)
    limit = final.start() if final else len(text)
    candidates = boundaries(
        tokenizer,
        ids,
        text,
        limit,
        math.ceil(0.30 * n),
        min(math.floor(0.60 * n), n - 32, len(ids) - 32),
    )
    best = min(
        (item for item in candidates if item[1]),
        key=lambda item: (abs(item[0] - n / 2), item[0]),
        default=None,
    )
    return (best[1], best[0]) if best else None


def wrong_state(tokenizer, ids, text):
    final = FINAL.search(text)
    body = (text[: final.start()] if final else text).rstrip()
    length = len(tokenizer.encode(body, add_special_tokens=False))
    if 0 < length <= 500 and balanced(body):
        return body, length
    candidates = [
        (i, state)
        for i, state in boundaries(tokenizer, ids, text, len(body), 246, 504)
        if state and 250 <= len(tokenizer.encode(state, add_special_tokens=False)) <= 500
    ]
    if candidates:
        _, state = max(candidates)
        return state, len(tokenizer.encode(state, add_special_tokens=False))
