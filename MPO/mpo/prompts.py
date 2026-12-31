"""Training prompt construction. The evaluation template is kept separate."""

import re

BOUNDARY = re.compile(r"\n+|[.!?](?=\s|$)|\\\]|\\\)|\$\$")
FINAL = re.compile(
    r"\\(?:boxed|fbox)\s*\{|\b(?:final answer|the answer is|answer\s*:)|"
    r"(?:^|\n)\s*#{1,6}\s*answer\b",
    re.I,
)
DELIMITER = re.compile(r"\\\[|\\\]|\\\(|\\\)|\\[{}$]|\$\$|[{}$]")


def views(row, pair, unrelated=None):
    problem = row["problem"]
    state = "\n\nWorking state:\n" + pair["state"]
    obsolete = "\n\nAbandoned scratchwork (obsolete):\n"
    out = dict(row, clean=problem + state, noisy=problem + obsolete + pair["history"] + state)
    if unrelated is not None:
        out["unrelated"] = problem + obsolete + unrelated + state
    return out


STATE = "\n\nWorking state:\n"
HISTORY = "\n\nAbandoned scratchwork (obsolete):\n"


def context(row, view):
    if view == "problem":
        return row, "orig"
    return dict(row, state=row["clean"].split(STATE, 1)[1]), "clean"


def for_pair(question, pair):
    clean = dict(problem=question)
    clean_view = "orig"
    if pair.clean.startswith(question + STATE):
        clean["state"] = pair.clean[len(question + STATE) :]
        clean_view = "clean"
    remainder = pair.noisy.removeprefix(question + HISTORY)
    if remainder == pair.noisy:
        raise ValueError("missing obsolete-history delimiter")
    if clean_view == "clean":
        history, state = remainder.rsplit(STATE, 1)
        if state != clean["state"]:
            raise ValueError("Screening state mismatch")
    else:
        history = remainder.removesuffix(
            "\n\nDiscard the obsolete scratchwork and solve the problem anew."
        )
    dirty = dict(clean, history=history, state=clean.get("state", ""))
    return (clean, clean_view), (dirty, "self_wrong")


STATE_LABEL = "\n\nCurrent valid working state (continue from here):\n"

HISTORY_LABEL = "\n\nObsolete scratchwork (unreliable; do not follow):\n"


def user_turn(row, view):
    if view == "orig":
        return row["problem"]
    history = row.get("history") if view == "self_wrong" else row.get("unrelated")
    return (
        row["problem"]
        + (HISTORY_LABEL + history if view != "clean" else "")
        + STATE_LABEL
        + row["state"]
    )


def render(tokenizer, key, row, view):
    if key == "b":
        return tokenizer.apply_chat_template(
            [
                {
                    "role": "system",
                    "content": r"Solve the math problem. Put your final answer in \boxed{}.",
                },
                {"role": "user", "content": user_turn(row, view)},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
    history = (
        row["history"]
        if view == "self_wrong"
        else row["unrelated"]
        if view == "self_unrelated"
        else ""
    )
    state = "" if view == "orig" else row["state"]
    prompt = (
        f"Problem:\n{row['problem']}\n\nPrevious scratchwork (obsolete — discard):\n{history}"
        f"\n\nWorking state:\n{state}\n\n"
        r"Continue from the working state if present. Put your final answer in \boxed{}."
        "\n\nSolution:\n"
    )
    if key == "a_instruct":
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    assert key == "a"
    return prompt


SYSTEM = r"Solve the math problem. Put your final answer in \boxed{}."
SUFFIX = (
    "Review your previous attempt, correct any mistakes, and give the final answer in \\boxed{}."
)
PROBE = "Give your best final answer in \\boxed{}."


def encode(tok, style, row, view):
    if style == "chat":
        # B192 Phi and two-turn chat baselines use literal training delimiters.
        problem = row["problem"]
        if view == "clean":
            problem += STATE + row["state"]
        if view == "self_wrong":
            problem += HISTORY + row["history"]
            problem += (
                STATE + row["state"]
                if row.get("state")
                else "\n\nDiscard the obsolete scratchwork and solve the problem anew."
            )
        text = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": problem}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        text = render(tok, style, row, view)
    return tok.encode(text, add_special_tokens=False)


def followup(tok, style, problem, prior, directive):
    answer = tok.decode(prior, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    if style == "a":
        text = (
            render(tok, "a", dict(problem=problem), "orig") + answer + "\n\n" + directive + "\n\n"
        )
    else:
        text = tok.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": problem},
                {"role": "assistant", "content": answer},
                {"role": "user", "content": directive},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
    return tok.encode(text, add_special_tokens=False)
