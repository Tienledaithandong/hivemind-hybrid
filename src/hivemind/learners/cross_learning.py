"""Cross Learning (Borgers & Sarin): pi += alpha * r * (e_a - pi)."""

from __future__ import annotations

import torch
import torch.nn.functional as functional

from hivemind.learners.base import RL_RULES, RLRule


@RL_RULES.register("cl")
class CrossLearning(RLRule):
    """Reward-weighted move of the policy towards the arm just played."""

    def delta(
        self,
        policies: torch.Tensor,
        arms: torch.Tensor,
        rewards: torch.Tensor,
        alpha: float,
    ) -> torch.Tensor:
        """Return ``alpha * r * (onehot(a) - pi)``."""
        onehot = functional.one_hot(arms, policies.shape[-1]).to(policies.dtype)
        return alpha * rewards.unsqueeze(-1) * (onehot - policies)


@RL_RULES.register("mcl")
class MaynardCrossLearning(RLRule):
    """Maynard-CL with a per-agent EMA reward baseline (Ac2).

    ``delta = alpha * (onehot(a) - pi) * g`` with ``g = min(r / v_hat, cap)``
    and ``v_hat_i = (1 - eta_b) * v_hat_i + eta_b * r_i`` (updated *before* the
    step, as in the original ``streaming_maynard_cross_learning``).

    * ``v_hat`` starts at the first observed reward and is floored at
      ``v_floor`` so a zero first reward cannot divide by zero.
    * Simplex: the move is ``c * (e_a - pi)`` with ``c = alpha * g``; it stays
      valid iff ``c <= 1``. ``g`` is clipped to ``cap`` so ``c <= alpha * cap``
      (reported by :meth:`max_step`, checked together with beta in Population).
    * With ``cap`` large and ``v_hat = 1`` this is Cross Learning.
    """

    def __init__(
        self, eta_b: float = 0.01, cap: float = 5.0, v_floor: float = 1e-3
    ) -> None:
        """Set baseline rate ``eta_b`` in (0, 1], ratio cap and baseline floor."""
        if not 0.0 < eta_b <= 1.0:
            raise ValueError("eta_b must be in (0, 1]")
        if cap <= 0.0 or v_floor <= 0.0:
            raise ValueError("cap and v_floor must be positive")
        self.eta_b, self.cap, self.v_floor = float(eta_b), float(cap), float(v_floor)
        self.baseline: torch.Tensor | None = None

    def max_step(self, alpha: float) -> float:
        """Return ``alpha * cap``."""
        return alpha * self.cap

    def delta(
        self,
        policies: torch.Tensor,
        arms: torch.Tensor,
        rewards: torch.Tensor,
        alpha: float,
    ) -> torch.Tensor:
        """Return ``alpha * min(r / v_hat, cap) * (onehot(a) - pi)``."""
        if self.baseline is None:
            self.baseline = rewards.clone()
        else:
            self.baseline = (1.0 - self.eta_b) * self.baseline + self.eta_b * rewards
        ratio = (rewards / self.baseline.clamp(min=self.v_floor)).clamp(max=self.cap)
        onehot = functional.one_hot(arms, policies.shape[-1]).to(policies.dtype)
        return alpha * ratio.unsqueeze(-1) * (onehot - policies)
