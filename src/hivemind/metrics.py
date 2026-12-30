"""Pure functions turning policies and curves into the study's metrics."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class AgentShares:
    """Per-run fractions of agents in each end state, each of shape ``(R,)``."""

    ok: torch.Tensor
    lock: torch.Tensor
    undecided: torch.Tensor


def classify_agents(policies: torch.Tensor, optimal: int, theta: float) -> AgentShares:
    """Split agents into converged-correct, locked-in-wrong and undecided.

    An agent is *decided* when its largest probability exceeds ``theta``; it is
    correct if that arm is ``optimal`` and locked-in otherwise.
    """
    top, arm = policies.max(dim=-1)
    decided = top > theta
    correct = decided & (arm == optimal)
    lock = decided & (arm != optimal)
    return AgentShares(
        ok=correct.float().mean(dim=1),
        lock=lock.float().mean(dim=1),
        undecided=(~decided).float().mean(dim=1),
    )


def optimal_probability(policies: torch.Tensor, optimal: int) -> torch.Tensor:
    """Mean over agents of pi(optimal arm), shape ``(R,)``."""
    return policies[..., optimal].mean(dim=1)


def first_crossing(
    curve: torch.Tensor, threshold: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """First step where ``curve > threshold`` for each run.

    Args:
        curve: ``(R, T)`` values over time.
        threshold: level to exceed.

    Returns:
        ``(step, censored)``. Runs that never cross get ``step = T`` and
        ``censored = True``.

    """
    above = curve > threshold
    reached = above.any(dim=1)
    first = above.float().argmax(dim=1)
    steps = torch.where(reached, first, torch.full_like(first, curve.shape[1]))
    return steps, ~reached


def regret_auc(reward_curve: torch.Tensor, optimal_value: float) -> torch.Tensor:
    """Cumulative regret per run: sum_t (q*_max - mean reward at t)."""
    return (optimal_value - reward_curve).sum(dim=1)


def policy_entropy(policies: torch.Tensor) -> torch.Tensor:
    """Mean over agents of the entropy of each policy, shape ``(R,)``."""
    safe = policies.clamp_min(1e-12)
    return -(policies * safe.log()).sum(dim=-1).mean(dim=1)


def policy_spread(policies: torch.Tensor) -> torch.Tensor:
    """Disagreement between agents: std over agents of pi, averaged over arms."""
    return policies.std(dim=1).mean(dim=-1)
