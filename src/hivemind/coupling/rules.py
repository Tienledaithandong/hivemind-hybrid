"""Built-in coupling rules, partner samplers and schedules."""

from __future__ import annotations

import math

import torch

from hivemind.coupling.base import (
    COUPLINGS,
    PARTNER_SAMPLERS,
    SCHEDULES,
    CouplingRule,
    PartnerSampler,
    Schedule,
)


@COUPLINGS.register("none")
class NoCoupling(CouplingRule):
    """Agents never copy: independent learners."""

    def copy_probability(
        self, rewards: torch.Tensor, partners: torch.Tensor
    ) -> torch.Tensor:
        """Return zeros."""
        return torch.zeros_like(rewards)


@COUPLINGS.register("success")
class SuccessCoupling(CouplingRule):
    """Imitation of success (baseline): copy with probability = partner reward."""

    def copy_probability(
        self, rewards: torch.Tensor, partners: torch.Tensor
    ) -> torch.Tensor:
        """Return the partner's reward (rewards live in [0, 1])."""
        return rewards.gather(1, partners)


@COUPLINGS.register("neutral_matched")
class NeutralMatchedCoupling(CouplingRule):
    """Rate-matched control: copy with the population-mean reward of this step.

    The expected copy rate equals that of ``success`` but does not depend on
    the partner, so any selection by partner quality is removed (H3).
    """

    def copy_probability(
        self, rewards: torch.Tensor, partners: torch.Tensor
    ) -> torch.Tensor:
        """Return the per-run mean reward, broadcast to ``(R, N)``."""
        return rewards.mean(dim=1, keepdim=True).expand_as(rewards)


@COUPLINGS.register("anti")
class AntiCoupling(CouplingRule):
    """Reversed control: copy with probability 1 - partner reward."""

    def copy_probability(
        self, rewards: torch.Tensor, partners: torch.Tensor
    ) -> torch.Tensor:
        """Return ``1 - r_partner`` (rewards live in [0, 1])."""
        return 1.0 - rewards.gather(1, partners)


@PARTNER_SAMPLERS.register("complete")
class CompletePartners(PartnerSampler):
    """Uniform partner among the other N - 1 agents (no N x N matrix)."""

    def sample(self, uniforms: torch.Tensor) -> torch.Tensor:
        """Shift by a uniform offset in [1, N - 1] so nobody picks themselves."""
        size = uniforms.shape[1]
        if size < 2:
            raise ValueError("coupling needs a population of at least 2 agents")
        offsets = 1 + (uniforms * (size - 1)).long().clamp_(max=size - 2)
        own = torch.arange(size, device=uniforms.device).unsqueeze(0)
        return (own + offsets) % size


@SCHEDULES.register("constant")
class ConstantSchedule(Schedule):
    """A value that never changes."""

    def __init__(self, value: float, horizon: int | None = None) -> None:
        """Store the constant ``value`` (``horizon`` is accepted and unused)."""
        self._value = float(value)

    def __call__(self, step: int) -> float:
        """Return the constant."""
        return self._value

    def maximum(self) -> float:
        """Return the constant."""
        return self._value


@SCHEDULES.register("exp_decay")
class ExpDecaySchedule(Schedule):
    """``beta_t = beta0 * exp(-t / tau)`` (Hu1, "agree then release").

    ``tau`` is given either as a fraction of the horizon (``tau_frac``) or in
    steps (``tau_steps``); exactly one must be set. The maximum is ``beta0``
    (at t = 0), so ``alpha + beta0 <= 1`` implies ``alpha + beta_t <= 1``.
    """

    def __init__(
        self,
        value: float,
        horizon: int | None = None,
        tau_frac: float | None = None,
        tau_steps: float | None = None,
    ) -> None:
        """Resolve ``tau`` from ``tau_frac * horizon`` or ``tau_steps``."""
        if (tau_frac is None) == (tau_steps is None):
            raise ValueError("set exactly one of tau_frac and tau_steps")
        if tau_frac is not None:
            if horizon is None:
                raise ValueError("tau_frac needs the horizon (train length)")
            tau_steps = tau_frac * horizon
        if tau_steps <= 0:
            raise ValueError("tau must be positive")
        self._beta0 = float(value)
        self.tau = float(tau_steps)

    def __call__(self, step: int) -> float:
        """Return ``beta0 * exp(-step / tau)``."""
        return self._beta0 * math.exp(-step / self.tau)

    def maximum(self) -> float:
        """Return ``beta0``."""
        return self._beta0


@COUPLINGS.register("fermi_ema")
class FermiEMACoupling(CouplingRule):
    """Fermi imitation on EMA value estimates (Ac1).

    Each agent keeps ``v_i = (1 - eta) * v_i + eta * r_i`` (EMA of its own
    reward). Agent ``i`` copies partner ``j`` with probability
    ``sigmoid(s * (v_j - v_i))``.

    * ``v`` is initialised to the first observed reward (via :meth:`observe`).
      Before that (step 0) the current rewards stand in for ``v``.
    * ``copy_probability`` uses ``v`` from *previous* steps; the state is
      updated afterwards in :meth:`observe` (one-step lag, no self-reference).
    * ``s = 0`` gives a constant 0.5 (reward-blind coin); ``eta = 1`` gives a
      pairwise Fermi rule on the previous step's rewards; ``eta -> 0`` freezes
      ``v`` at the first reward.
    """

    def __init__(self, eta: float = 0.05, s: float = 10.0) -> None:
        """Set EMA rate ``eta`` in (0, 1] and selection strength ``s`` >= 0."""
        if not 0.0 < eta <= 1.0:
            raise ValueError("eta must be in (0, 1]")
        if s < 0.0:
            raise ValueError("s must be >= 0")
        self.eta, self.s = float(eta), float(s)
        self.values: torch.Tensor | None = None

    def copy_probability(
        self, rewards: torch.Tensor, partners: torch.Tensor
    ) -> torch.Tensor:
        """Return ``sigmoid(s * (v_partner - v_own))``."""
        values = rewards if self.values is None else self.values
        return torch.sigmoid(self.s * (values.gather(1, partners) - values))

    def observe(self, rewards: torch.Tensor) -> None:
        """Initialise ``v`` with the first rewards, then update the EMA."""
        if self.values is None:
            self.values = rewards.clone()
        else:
            self.values = (1.0 - self.eta) * self.values + self.eta * rewards


@COUPLINGS.register("constant_rate")
class ConstantRateCoupling(CouplingRule):
    """Rate-matched control for Ac1: copy with a fixed probability ``p``.

    Independent of rewards and of the partner, so it reproduces the copy
    *rate* of a Fermi rule (about 0.5 at every reward level) while removing
    any selection by partner quality. ``p = 0.5`` equals Fermi with ``s = 0``.
    """

    def __init__(self, p: float = 0.5) -> None:
        """Set the copy probability ``p`` in [0, 1]."""
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be in [0, 1]")
        self.p = float(p)

    def copy_probability(
        self, rewards: torch.Tensor, partners: torch.Tensor
    ) -> torch.Tensor:
        """Return a constant ``p`` of shape ``(R, N)``."""
        return torch.full_like(rewards, self.p)
