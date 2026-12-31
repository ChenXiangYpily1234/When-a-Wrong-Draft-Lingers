"""One on-policy collection, including the two-round comparator protocols."""

import math
from collections import defaultdict
from dataclasses import dataclass

import torch
from k16_16k.grading import grade

from .credit import mrt_credit, score_credit, vine_credit
from .crossq import permute
from .layout import screen_enabled
from .pairing import analyze, select, suffix_matches
from .prompts import PROBE, SUFFIX, context, encode, followup, for_pair
from .update import Alignment, Group


@dataclass
class RolloutGroup:
    index: int
    prompts: list
    responses: list
    rewards: list
    trained: int
    desc: dict
    credit: list | None = None

    def on_device(self, device, version):
        tensor = lambda x: torch.tensor(x, dtype=torch.long, device=device)
        inputs = [tensor(x) for x in self.prompts[: self.trained]]
        multi = (
            inputs if any(q != self.prompts[0] for q in self.prompts[1 : self.trained]) else None
        )
        return Group(
            inputs[0][None],
            [tensor(v) for v in self.responses[: self.trained]],
            self.rewards[: self.trained],
            version,
            prefixes=multi,
            credit=self.credit,
        )


def draw_seed(cfg, step, start, i, rank, world, offset):
    if cfg["prompt"] == "chat":
        return cfg["seed"] + (start // world + i + 1) * 100000 + rank * 1000 + offset
    return cfg["seed"] + step * 4096 + rank * 8 * math.ceil(cfg["groups"] / world) + 8 * i + offset


def comparator(method, rewards, responses, step, stage_steps):
    first, second = rewards[:4], rewards[4:]
    if method == "SCoRe":
        a, b = score_credit(first, second, stage=1 if step <= stage_steps else 2)
        return 8, [(x.advantage, x.reference_beta) for x in (*a, *b)]
    if method == "RISE":
        return 8, [(float(r), 0.0) for r in rewards]
    probes = [second[:2], second[2:]]
    if method == "MRT":
        credit = mrt_credit(first[:2], first[2:], probes)
    elif method == "VinePPO":
        lengths = list(map(len, responses[:2]))
        credit = vine_credit(
            first[:2], first[2:], probes, lengths, [max(1, n // 2) for n in lengths]
        )
    else:
        raise ValueError("Unknown two-round method")
    return 2, [(a, 0.01) for a in credit]


def collect(cfg, plan, rank, world, step, start, n, tok, sampler):
    """Each returned group charges all eight samples, including probes."""
    keys = list(range(rank, len(plan), world))
    if not keys:
        return []
    prefixes = [encode(tok, cfg["prompt"], *context(*plan[k])) for k in keys]
    count = 4 if cfg["two_rounds"] else 8

    def run(prompts, offset):
        seeds = [
            draw_seed(cfg, step, start, i, rank, world, j + offset)
            for i in range(len(keys))
            for j in range(count)
        ]
        if len(seeds) != len(prompts) or len(set(seeds)) != len(seeds):
            raise ValueError("Sample seed collision")
        output = sampler.generate(prompts, seeds)
        if len(output) != len(seeds) or any(not 0 < len(v) <= cfg["cap"] for v in output):
            raise ValueError("Incomplete rollout")
        return [output[i : i + count] for i in range(0, len(output), count)]

    responses = run([p for p in prefixes for _ in range(count)], 0)
    expanded = [[p] * count for p in prefixes]
    if cfg["two_rounds"]:
        revision = cfg["method"] in ("SCoRe", "RISE")
        follow = []
        for i, k in enumerate(keys):
            row, _ = plan[k]
            for seq in responses[i][: (4 if revision else 2)]:
                prior = seq if revision else seq[: max(1, len(seq) // 2)]
                prompt = followup(
                    tok, cfg["prompt"], row["problem"], prior, SUFFIX if revision else PROBE
                )
                follow.extend([prompt] * (1 if revision else 2))
        second = run(follow, 4)
        for i in range(len(keys)):
            responses[i].extend(second[i])
            expanded[i].extend(follow[4 * i : 4 * i + 4])
    out = []
    for i, k in enumerate(keys):
        row, view = plan[k]
        ids = responses[i]
        texts = tok.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        rewards = [int(bool(grade(t, row["truth"]))) for t in texts]
        mix = "all_correct" if all(rewards) else "mixed" if any(rewards) else "all_wrong"
        correct, wrong = [], []
        if cfg["screen"] != "none" and view == "problem":
            correct, wrong = analyze(tok, ids, texts, rewards, cfg["cap"], True, True)
        desc = dict(
            id=row["id"],
            view=view,
            lengths=list(map(len, ids)),
            mix=mix,
            correct=correct,
            wrong=wrong,
        )
        trained, credit = 8, None
        if cfg["two_rounds"]:
            stage_steps = max(1, round(math.ceil(n / cfg["groups"]) * 0.30))
            trained, credit = comparator(cfg["method"], rewards, ids, step, stage_steps)
        out.append(RolloutGroup(k, expanded[i], ids, rewards, trained, desc, credit))
    return out


def harvest(buffer, plan, groups):
    for i, (row, view) in enumerate(plan):
        d = groups[i].desc
        if row["id"] != d["id"] or view != d["view"]:
            raise ValueError("Rollout order mismatch")
        if view == "problem" and d["mix"] == "mixed":
            match = suffix_matches(d["correct"], d["wrong"], 1)
            if match:
                buffer.push(row, match[0])


def plan_pairs(cfg, plan, groups, tok, step):
    by_key = defaultdict(list)
    if cfg["screen"] == "none":
        return by_key
    descs = [groups[k].desc for k in range(len(plan))]
    slots = []
    for k, (row, view) in enumerate(plan):
        desc = descs[k]
        if not screen_enabled(view, desc["mix"], cfg["screen"]) and not (
            view == "clean" and cfg["reuse_clean_screen"]
        ):
            continue
        pairs = select(
            row, view, desc, descs, cfg["screen"], cfg["max_pairs"], 512, cfg["seed"] + step
        )
        for p in pairs:
            if p.kind == "mixed_suffix":
                if not groups[k].rewards[p.draw] or not 32 <= p.stop - p.start <= 1024:
                    raise ValueError("Invalid successful suffix")
            if cfg["cross_question"]:
                slots.append((k, row, p))
            else:
                by_key[k].append(p)
    if cfg["cross_question"]:
        for k, p in permute(slots, tok, cfg["prompt"]):
            by_key[k].append(p)
    return by_key


def align(tok, style, row, pair, group, device):
    clean, dirty = for_pair(row["problem"], pair)

    def tensor(prompt):
        return torch.tensor(encode(tok, style, *prompt), device=device, dtype=torch.long)[None]

    tokens = group.responses[pair.draw][pair.start : pair.stop]
    if not len(tokens):
        raise ValueError("Empty alignment target")
    return Alignment(tensor(clean), tensor(dirty), tokens, pair.kind)


def balance(keys, groups, world, position, screen):
    """Keep each whole group on one worker and distribute estimated token load."""
    loads = [0] * world
    weights = {}
    for k in keys:
        d = groups[k].desc
        weights[k] = sum(d["lengths"])
        if screen and d["correct"] and d["wrong"]:
            weights[k] += 2 * min(1024, max(d["lengths"]))
    owners = {}
    for k in sorted(keys, key=lambda k: (-weights[k], k)):
        rank = min(range(world), key=lambda i: (loads[i], (i - position) % world))
        owners[k] = rank
        loads[rank] += weights[k]
    return owners
