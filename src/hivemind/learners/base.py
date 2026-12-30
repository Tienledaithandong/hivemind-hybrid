"""Individual (RL) learning-rule interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from hivemind.registry import Registry


class RLRule(ABC):
    """Computes how each agent's own experience changes its policy."""

    @abstractmethod
    def delta(
        self,
        policies: torch.Tensor,
        arms: torch.Tensor,
        rewards: torch.Tensor,
        alpha: float,
    ) -> torch.Tensor:
        """Return the policy change.

        Args:
            policies: ``(R, N, A)`` current policies.
            arms: ``(R, N)`` arms pulled this step.
            rewards: ``(R, N)`` rewards received.
            alpha: learning rate.

        Returns:
            ``(R, N, A)`` additive change; rows must sum to zero.

        """

    def max_step(self, alpha: float) -> float:
        """Return an upper bound on the interpolation weight per step.

        The policy moves by at most this fraction towards a vertex; the
        population requires ``max_step + beta_max <= 1`` (simplex validity).
        """
        return alpha


RL_RULES: Registry[RLRule] = Registry("rl rule")
