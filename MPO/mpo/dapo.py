"""DAPO mechanics for budget-matched runs."""

from collections import deque

import torch


class DynamicGroups:
    """Collect mixed groups with an unchanged policy; count every rollout."""

    def __init__(self, target_groups=8):
        self.target_groups = target_groups
        self.pending = deque()
        self.generated = self.filtered = self.excess = 0

    def offer(self, group, binary_rewards):
        if len(binary_rewards) != 8 or any(r not in (0, 1) for r in binary_rewards):
            raise ValueError("DAPO expects eight binary correctness rewards per group")
        self.generated += 1
        if 0 < sum(binary_rewards) < len(binary_rewards):
            self.pending.append(group)
        else:
            self.filtered += 1

    def take(self, *, final=False):
        if len(self.pending) < self.target_groups and not final:
            return []
        # Once the policy changes, excess trajectories may no longer enter the next update.
        groups = [self.pending.popleft() for _ in range(min(self.target_groups, len(self.pending)))]
        self.excess += len(self.pending)
        self.pending.clear()
        return groups


def shaped_reward(binary_reward, tokens, cap=2048, buffer=512, penalty=1.0):
    if not 0 < buffer <= cap or not 0 <= tokens <= cap:
        raise ValueError("invalid cap, buffer or response length")
    return binary_reward - penalty * max(0.0, (tokens - (cap - buffer)) / buffer)


def token_loss_sum(new_logprob, old_logprob, advantage):
    """Unnormalized loss, divided by all accepted response tokens by caller."""
    if new_logprob.shape != old_logprob.shape:
        raise ValueError("new and rollout policy positions must match")
    ratio = (new_logprob.float() - old_logprob.detach().float()).exp()
    return -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.28) * advantage).sum()
