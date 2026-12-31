"""Select screening pairs using only the current batch and queued contexts."""

import random
from dataclasses import dataclass

from k16_16k.grader import extract_answer

from .prompts import views
from .slicer import correct_state, wrong_state

TYPES = ("mixed_suffix", "all_correct", "all_wrong", "reentry")


@dataclass(frozen=True)
class Pair:
    kind: str
    clean: str
    noisy: str
    draw: int
    start: int
    stop: int


def analyze(tokenizer, ids, texts, rewards, cap, need_correct, need_wrong):
    correct, wrong = [], []
    seen = set()
    for draw, (tokens, text, reward) in enumerate(zip(ids, texts, rewards, strict=True)):
        if reward and need_correct:
            cut = correct_state(tokenizer, tokens, text)
            if cut and cut[0] not in seen:
                seen.add(cut[0])
                correct.append((draw, *cut))
        elif not reward and need_wrong:
            cut = wrong_state(tokenizer, tokens, text)
            if cut:
                parsed = bool(extract_answer(text)) and len(tokens) < cap
                wrong.append((not parsed, draw, *cut))
    return correct, sorted(wrong)


def histories(candidates):
    seen = set()
    for _, draw, history, length in candidates:
        if history not in seen:
            seen.add(history)
            yield draw, history, length


def suffix_matches(correct, wrong, limit):
    return [
        dict(
            correct_draw=draw,
            state=state,
            split=split,
            wrong_draw=donor,
            history=history,
            history_tokens=length,
        )
        for (draw, state, split), (donor, history, length) in zip(correct[:limit], histories(wrong))
    ]


def select(row, view, group, others, mode, limit, aw_cap, seed):
    mix, lengths, correct, wrong = (group[key] for key in ("mix", "lengths", "correct", "wrong"))
    if mode == "none":
        return []
    if view == "clean":
        cap = aw_cap if mix == "all_wrong" else 1024
        return [
            Pair("reentry", row["clean"], row["noisy"], draw, 0, min(length, cap))
            for draw, length in enumerate(lengths)
            if length
        ][:limit]
    if mix == "all_wrong":
        if mode != "all_groups":
            return []
        # Choose reference draws before inspecting or filtering the history pool.
        refs = random.Random(seed).sample(
            [draw for draw, length in enumerate(lengths) if length],
            min(limit, sum(bool(length) for length in lengths)),
        )
        donors = [(draw, history, length) for _, draw, history, length in wrong]
        work = []
        for ref in refs:
            donor = next((entry for entry in donors if entry[0] != ref), None)
            if donor is None:
                continue
            draw, history, _ = donor
            noisy = (
                row["problem"]
                + "\n\nAbandoned scratchwork (obsolete):\n"
                + history
                + "\n\nDiscard the obsolete scratchwork and solve the problem anew."
            )
            work.append(Pair("all_wrong", row["problem"], noisy, ref, 0, min(lengths[ref], aw_cap)))
        return work
    if mix == "all_correct":
        if mode == "mixed_suffix":
            return []
        wrong = sorted(
            entry for other in others if other["id"] != row["id"] for entry in other["wrong"]
        )
    work = []
    for match in suffix_matches(correct, wrong, limit):
        context = views(row, match)
        draw, start = match["correct_draw"], match["split"]
        work.append(
            Pair(
                "mixed_suffix" if mix == "mixed" else mix,
                context["clean"],
                context["noisy"],
                draw,
                start,
                min(lengths[draw], start + 1024),
            )
        )
    return work
