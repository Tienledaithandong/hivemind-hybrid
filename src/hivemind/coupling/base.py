"""Imitation-coupling interfaces: who is copied, and with what probability."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from hivemind.registry import Registry


class CouplingRule(ABC):
    """Decides the probability that agent i copies its partner this step."""

    @abstractmethod
    def copy_probability(
        self, rewards: torch.Tensor, partners: torch.Tensor
    ) -> torch.Tensor:
        """Return an ``(R, N)`` tensor of copy probabilities in [0, 1].

        Args:
            rewards: ``(R, N)`` rewards observed this step.
            partners: ``(R, N)`` index of the partner chosen by each agent.

        """

    def observe(self, rewards: torch.Tensor) -> None:
        """Observe rewards (hook for stateful rules; stateless rules ignore it)."""
        return None


class PartnerSampler(ABC):
    """Chooses an imitation partner for every agent."""

    @abstractmethod
    def sample(self, uniforms: torch.Tensor) -> torch.Tensor:
        """Map ``(R, N)`` U[0, 1) draws to ``(R, N)`` partner indices."""


class Schedule(ABC):
    """A time-dependent scalar such as the coupling strength beta_t."""

    @abstractmethod
    def __call__(self, step: int) -> float:
        """Return the value at ``step`` (0-based)."""

    @abstractmethod
    def maximum(self) -> float:
        """Return an upper bound over all steps (for validity checks)."""


COUPLINGS: Registry[CouplingRule] = Registry("coupling rule")
PARTNER_SAMPLERS: Registry[PartnerSampler] = Registry("partner sampler")
SCHEDULES: Registry[Schedule] = Registry("schedule")
