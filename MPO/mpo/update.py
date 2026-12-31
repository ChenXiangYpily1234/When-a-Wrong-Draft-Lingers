"""Shared single-device effective-batch update for already verified rollout groups."""

from collections import defaultdict
from dataclasses import dataclass
from time import monotonic
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .dapo import shaped_reward
from .grad_guard import combine, combine_sign_gate
from .kernels import add_gradients, response_logits_batch, screen


@dataclass
class Group:
    prefix: torch.Tensor
    responses: list[torch.Tensor]
    rewards: list[int]
    policy_version: int
    engine_scores: Optional[list] = None
    old_scores: Optional[list] = None
    ref_scores: Optional[list] = None
    prefixes: Optional[list] = None
    credit: Optional[list] = None


@dataclass
class Alignment:
    clean: torch.Tensor
    noisy: torch.Tensor
    tokens: torch.Tensor
    kind: str = "mixed_suffix"


def microbatches(groups, size, sort_lengths):
    entries = [
        (group_index, j)
        for group_index, group in enumerate(groups)
        for j in range(len(group.responses))
    ]
    if sort_lengths:

        def total_length(entry):
            i, j = entry
            g = groups[i]
            prefix = g.prefix if g.prefixes is None else g.prefixes[j]
            return prefix.shape[-1] + len(g.responses[j])

        entries.sort(key=total_length, reverse=True)
        batch = []
        longest = 0
        for entry in entries:
            length = total_length(entry)
            if batch and (len(batch) == size or (len(batch) + 1) * longest > 4600):
                yield batch
                batch = []
            if not batch:
                longest = length
            batch.append(entry)
        if batch:
            yield batch
    else:
        for group_index, group in enumerate(groups):
            for start in range(0, len(group.responses), size):
                yield [
                    (group_index, j) for j in range(start, min(start + size, len(group.responses)))
                ]


def packed_inputs(model, groups, entries, pad_id):
    prefixes = [
        (groups[i].prefixes[j] if groups[i].prefixes is not None else groups[i].prefix).flatten()
        for i, j in entries
    ]
    responses = [groups[i].responses[j] for i, j in entries]
    if not responses or any(t.numel() == 0 for t in responses):
        raise ValueError("empty response mask")
    lengths = [len(prefix) + len(ids) for prefix, ids in zip(prefixes, responses, strict=True)]
    width = max(lengths)
    if len({i for i, _ in entries}) == 1 and groups[entries[0][0]].prefixes is None:
        logits = response_logits_batch(model, prefixes[0][None], responses, pad_id)
    else:
        inputs = prefixes[0].new_full((len(entries), width), pad_id)
        mask = torch.zeros_like(inputs)
        first = min(len(prefix) for prefix in prefixes) - 1
        for row, (prefix, ids, length) in enumerate(zip(prefixes, responses, lengths, strict=True)):
            inputs[row, : len(prefix)] = prefix
            inputs[row, len(prefix) : length] = ids
            mask[row, :length] = 1
        output = model(
            input_ids=inputs, attention_mask=mask, use_cache=False, logits_to_keep=width - first
        ).logits
        logits = [
            output[row, len(prefix) - 1 - first : length - 1 - first]
            for row, (prefix, length) in enumerate(zip(prefixes, lengths, strict=True))
        ]
    return responses, logits, sum(lengths), len(entries) * width


@torch.no_grad()
def score_groups(
    model, tokenizer, groups, *, reference=False, temperature=0.7, micro=4, sort_lengths=False
):
    """Save selected full-vocab probabilities while the policy is frozen."""
    from contextlib import nullcontext

    model.eval()
    real_tokens = padded_tokens = 0
    with model.disable_adapter() if reference else nullcontext():
        points = [[None] * len(group.responses) for group in groups]
        for entries in microbatches(groups, micro, sort_lengths):
            responses, logits, real, padded = packed_inputs(
                model, groups, entries, tokenizer.pad_token_id
            )
            real_tokens += real
            padded_tokens += padded
            for (i, j), ids, scores in zip(entries, responses, logits, strict=True):
                points[i][j] = torch.cat(
                    [
                        F.log_softmax(block.float() / temperature, dim=-1)
                        .gather(-1, tokens[:, None])
                        .flatten()
                        for block, tokens in zip(scores.split(64), ids.split(64), strict=True)
                    ]
                )
        for group, scores in zip(groups, points, strict=True):
            if reference:
                group.ref_scores = scores
            else:
                group.old_scores = scores
    return real_tokens, padded_tokens


def clipped_surrogate(new, old, adv, high):
    ratio = (new - old).exp()
    unclipped = ratio * adv
    bounded = ratio.clamp(0.8, high) * adv
    return -torch.minimum(unclipped, bounded), ratio, bounded < unclipped


def pair_objective(model, tokenizer, pair, aux_loss):
    if aux_loss == "kl":
        with torch.no_grad():
            (clean,) = response_logits_batch(
                model, pair.clean, [pair.tokens], tokenizer.pad_token_id
            )
    (noisy,) = response_logits_batch(model, pair.noisy, [pair.tokens], tokenizer.pad_token_id)
    if aux_loss == "ce":
        return F.cross_entropy(noisy.float(), pair.tokens.long(), reduction="mean")
    assert aux_loss == "kl"
    return screen(clean, noisy)


def update(
    model,
    tokenizer,
    optimizer,
    groups,
    alignments,
    *,
    version,
    method,
    weight,
    ref_beta=0.01,
    temperature=0.7,
    cap=2048,
    micro_batch_size=4,
    aux_loss="kl",
    distributed=False,
    measure_entropy=True,
    sort_lengths=False,
    k3_clip=True,
    aux_gate_mode="default",
):
    if (not groups and not distributed) or any(group.policy_version != version for group in groups):
        raise ValueError("missing data or stale rollout version")
    dapo = method == "DAPO"
    if dapo and any(not 0 < sum(g.rewards) < len(g.rewards) for g in groups):
        raise ValueError("DAPO optimizer received an unfiltered group")
    if dapo and (alignments or weight):
        raise ValueError("DAPO is an RL-only comparator")
    params = [p for p in model.parameters() if p.requires_grad]
    device = params[0].device
    rl = torch.zeros(sum(p.numel() for p in params), device=device, dtype=torch.float32)
    screening = torch.zeros_like(rl)
    n_tokens = sum(len(ids) for group in groups for ids in group.responses)
    n_responses = sum(len(group.responses) for group in groups)
    n_pairs = len(alignments)
    if distributed:
        counts = torch.tensor([n_tokens, n_responses, n_pairs], device=device, dtype=torch.int64)
        dist.all_reduce(counts)
        n_tokens, n_responses, n_pairs = counts.tolist()
    if not n_tokens or not n_responses:
        raise ValueError("empty effective batch")
    entropy_sum = torch.zeros((), device=device, dtype=torch.float64)
    model.train()
    kl_values = defaultdict(list)
    kl_tokens = defaultdict(int)
    begin = monotonic()
    diagnostics = []
    extrema = []
    clamp_hits = torch.zeros((), device=device, dtype=torch.int64)
    logprob_diffs = []
    finite_checks = []
    high = 1.28 if dapo else 1.2
    real_tokens = padded_tokens = 0
    objective = torch.zeros(2, device=device, dtype=torch.float64)

    advantages = []
    for group in groups:
        rewards = group.rewards
        if dapo:
            rewards = [
                shaped_reward(r, len(ids), cap=cap, buffer=min(512, cap))
                for r, ids in zip(rewards, group.responses, strict=True)
            ]
        reward_tensor = torch.tensor(rewards, device=device, dtype=torch.float32)
        advantages.append(
            (reward_tensor - reward_tensor.mean()) / (reward_tensor.std(unbiased=False) + 1e-6)
        )
    for entries in microbatches(groups, micro_batch_size, sort_lengths):
        responses, scores, real, padded = packed_inputs(
            model, groups, entries, tokenizer.pad_token_id
        )
        real_tokens += real
        padded_tokens += padded
        losses = []
        for (i, j), logits, ids in zip(entries, scores, responses, strict=True):
            group = groups[i]
            adv = advantages[i]
            log_probs = F.log_softmax(logits.float() / temperature, dim=-1)
            if measure_entropy:
                for block in log_probs.detach().split(64):
                    entropy_sum -= (block.exp() * block).sum(dtype=torch.float64)
            curr = log_probs.gather(-1, ids[:, None]).flatten()
            del log_probs
            if group.old_scores is None or group.ref_scores is None:
                raise ValueError("missing frozen HF scores")
            old = group.old_scores[j]
            ref = group.ref_scores[j]
            advantage, beta = group.credit[j] if group.credit is not None else (adv[j], ref_beta)
            if isinstance(advantage, list):
                advantage = curr.new_tensor(advantage)
                if advantage.shape != curr.shape:
                    raise ValueError("VinePPO token advantage shape mismatch")

            losses_j, ratio, clipped = clipped_surrogate(curr, old, advantage, high)
            if method == "RISE":
                losses_j = -curr * advantage
            raw_delta = ref.float() - curr.float()
            with torch.no_grad():
                finite_checks.append(torch.isfinite(raw_delta).all())
                clamp_hits.add_((raw_delta.abs() > 15).sum())
            d = raw_delta.clamp(-15.0, 15.0) if k3_clip else raw_delta
            k3 = d.expm1() - d
            with torch.no_grad():
                finite_checks.append(
                    torch.isfinite(curr).all()
                    & torch.isfinite(ratio).all()
                    & torch.isfinite(k3).all()
                )
                diagnostics.append(
                    torch.stack(
                        (
                            ratio.sum(),
                            (ratio - 1).abs().sum(),
                            clipped.sum(),
                            ((ratio < 0.8) | (ratio > high)).sum(),
                            k3.sum(),
                        )
                    )
                )
                extrema.append(torch.stack((ratio.min(), ratio.max())))
                if group.engine_scores is not None:
                    engine = torch.as_tensor(
                        group.engine_scores[j], device=device, dtype=torch.float32
                    )
                    if engine.shape != old.shape:
                        raise FloatingPointError("invalid engine-sampled logprob telemetry shape")
                    finite_checks.append(torch.isfinite(engine).all())
                    logprob_diffs.append((engine - old).abs().mean())
            with torch.no_grad():
                denominator = n_tokens if dapo else n_responses * len(ids)
                objective[0] += losses_j.detach().sum() / denominator
                objective[1] += k3.detach().sum() / denominator
            loss = losses_j + beta * k3
            losses.append(loss.sum() / n_tokens if dapo else loss.mean() / n_responses)
        if losses:
            add_gradients(rl, params, torch.stack(losses).sum(), 1)
        del losses, scores, logits, curr
    rl_seconds = monotonic() - begin
    screen_started = monotonic()
    assert aux_loss in ("kl", "ce")
    for pair in alignments:
        kl = pair_objective(model, tokenizer, pair, aux_loss)
        if not torch.isfinite(kl) or kl.detach() < -1e-7:
            raise FloatingPointError("nonfinite or negative auxiliary objective")
        kl_values[pair.kind].append(float(kl.detach()))
        kl_tokens[pair.kind] += len(pair.tokens)
        add_gradients(screening, params, kl, 1 / n_pairs)
        del kl
    screening_seconds = monotonic() - screen_started
    metrics = torch.zeros(7, device=device, dtype=torch.float64)
    lo = torch.full((), float("inf"), device=device, dtype=torch.float32)
    hi = torch.zeros((), device=device, dtype=torch.float32)
    if diagnostics:
        metrics[:5] = torch.stack(diagnostics).sum(0, dtype=torch.float64)
        bounds = torch.stack(extrema)
        lo, hi = bounds[:, 0].min(), bounds[:, 1].max()
    if logprob_diffs:
        metrics[5] = torch.stack(logprob_diffs).sum(dtype=torch.float64)
        metrics[6] = len(logprob_diffs)
    finite = (
        torch.stack(finite_checks).all()
        if finite_checks
        else torch.ones((), device=device, dtype=torch.bool)
    )
    if distributed:
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if not finite.item():
        raise FloatingPointError("nonfinite HF scores, PPO ratio, reference KL or sampled logprob")
    coverage = torch.tensor([real_tokens, padded_tokens], device=device, dtype=torch.float64)
    collective_started = monotonic()
    if distributed:
        dist.all_reduce(rl)
        if weight:
            dist.all_reduce(screening)
        dist.all_reduce(clamp_hits)
        dist.all_reduce(metrics)
        dist.all_reduce(objective)
        dist.all_reduce(coverage)
        if measure_entropy:
            dist.all_reduce(entropy_sum)
        dist.all_reduce(lo, op=dist.ReduceOp.MIN)
        dist.all_reduce(hi, op=dist.ReduceOp.MAX)
        kinds = ("mixed_suffix", "all_correct", "all_wrong", "reentry")
        unknown = set(kl_values) - set(kinds)
        if unknown:
            raise ValueError(f"unknown screening pair type: {unknown}")
        breakdown = torch.tensor(
            [[len(kl_values[k]), sum(kl_values[k]), kl_tokens[k]] for k in kinds],
            device=device,
            dtype=torch.float64,
        )
        dist.all_reduce(breakdown)
        kl_values = {k: (int(n), total) for k, (n, total, _) in zip(kinds, breakdown.tolist()) if n}
        kl_tokens = {k: int(tokens) for k, (n, _, tokens) in zip(kinds, breakdown.tolist()) if n}
    else:
        kl_values = {k: (len(v), sum(v)) for k, v in kl_values.items()}
    (
        ratio_sum,
        ratio_shift,
        clip_count,
        outside_count,
        kl_sum,
        diff_sum,
        diff_count,
        ratio_min,
        ratio_max,
        entropy,
    ) = torch.cat((metrics, lo.reshape(1), hi.reshape(1), entropy_sum.reshape(1))).tolist()
    collective_seconds = monotonic() - collective_started if distributed else 0.0
    if aux_gate_mode == "pcgrad":
        r, s = float(rl.norm()), float(screening.norm())
        if not torch.isfinite(rl).all() or not torch.isfinite(screening).all():
            raise FloatingPointError("Nonfinite reduced gradient norm")
        raw = weight * screening
        cosine = float((rl / r).dot(screening / s)) if r > 1e-12 and s > 0 else None
        aux = raw
        projected = False
        if cosine is not None and cosine < 0.0:
            aux = raw - (torch.dot(raw, rl) / (torch.dot(rl, rl) + 1e-12)) * rl
            projected = True
        aux_raw_norm = float(raw.norm())
        aux_candidate_norm = float(aux.norm())
        skipped = r <= 1e-12
        scale = 0.0 if skipped else min(1.0, 0.20 * r / (aux_candidate_norm + 1e-12))
        applied = aux * scale
        rl.add_(applied)
        stats = dict(
            g_rl_norm=r,
            g_s_norm=s,
            g_screen_raw_weighted_norm=aux_raw_norm,
            g_aux_norm=float(applied.norm()),
            screen_to_rl_ratio=float(applied.norm()) / r if not skipped else 0.0,
            cos_rl_screen=cosine,
            cap_triggered=bool(aux_candidate_norm and not skipped and scale < 1),
            skipped_zero_rl_batch=int(skipped),
            aux_scale=scale,
            aux_gate_mode="pcgrad",
            projection_triggered=int(projected),
            g_aux_candidate_norm=aux_candidate_norm,
        )
    elif aux_gate_mode == "sign":
        merged, stats = combine_sign_gate(rl, screening, weight, 0.20)
        rl.copy_(merged)
        stats["aux_gate_mode"] = "sign"
    else:
        if aux_gate_mode != "default":
            raise ValueError("Unrecognized gradient merge")
        stats = combine(rl, screening, weight, 0.20)
        stats["aux_gate_mode"] = "default"

    if stats["screen_to_rl_ratio"] > 0.20 + 1e-8 or not torch.isfinite(rl).all():
        raise FloatingPointError("ineffective effective-batch gradient guard")
    offset = 0
    for param in params:
        end = offset + param.numel()
        param.grad = rl[offset:end].view_as(param).to(param.dtype)
        offset = end
    norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    if not torch.stack([torch.isfinite(p).all() for p in params]).all().item():
        raise FloatingPointError("nonfinite trained adapter")
    rl_loss, weighted_ref_kl, real_tokens, padded_tokens = torch.cat((objective, coverage)).tolist()
    return dict(
        **stats,
        nonfinite=False,
        rl_loss=rl_loss,
        objective_ref_kl=weighted_ref_kl,
        effective_token_ratio=real_tokens / padded_tokens if padded_tokens else None,
        optimizer_grad_norm=norm,
        policy_entropy=entropy / n_tokens if measure_entropy else None,
        collective_seconds=collective_seconds,
        aux_loss_type=aux_loss,
        aux_lambda=weight,
        effective_lambda=weight * stats["aux_scale"],
        raw_ratio=stats["g_screen_raw_weighted_norm"] / stats["g_rl_norm"]
        if stats["g_rl_norm"] > 1e-12
        else None,
        **{
            ("screen_kl_total" if aux_loss == "kl" else "ce_total"): sum(
                total for _, total in kl_values.values()
            )
            / n_pairs
            if n_pairs
            else None
        },
        screen_pairs={k: n for k, (n, _) in kl_values.items()},
        screen_tokens=dict(kl_tokens),
        screen_total_tokens=sum(kl_tokens.values()),
        **{
            ("screen_kl_by_type" if aux_loss == "kl" else "ce_by_type"): {
                k: total / n for k, (n, total) in kl_values.items()
            }
        },
        rl_seconds=rl_seconds,
        screening_seconds=screening_seconds,
        engine_processed_vs_hf_full_support_mean_abs_logprob_diff=diff_sum / diff_count
        if diff_count
        else None,
        k3_clamp_hits=int(clamp_hits) if k3_clip else 0,
        k3_clamp_hit_rate=int(clamp_hits) / n_tokens if k3_clip else 0,
        reference_k3=kl_sum / n_tokens,
        clip_fraction=clip_count / n_tokens,
        ratio_outside_clip_fraction=outside_count / n_tokens,
        ppo_ratio_mean=ratio_sum / n_tokens,
        ppo_ratio_abs_shift=ratio_shift / n_tokens,
        ppo_ratio_min=ratio_min,
        ppo_ratio_max=ratio_max,
        old_logprob_source="hf_" + str(model.config._attn_implementation),
        response_tokens=n_tokens,
    )
