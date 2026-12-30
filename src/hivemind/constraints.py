"""Policy constraints applied after every step (e.g. the Hu2 probability floor)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from hivemind.registry import Registry


class Constraint(ABC):
    """A map from policies to policies that must keep them on the simplex."""

    @abstractmethod
    def apply(self, policies: torch.Tensor) -> torch.Tensor:
        """Return the constrained ``(R, N, A)`` policies."""


CONSTRAINTS: Registry[Constraint] = Registry("constraint")


@CONSTRAINTS.register("none")
class NoConstraint(Constraint):
    """Identity: leaves the policies untouched (the baseline)."""

    def apply(self, policies: torch.Tensor) -> torch.Tensor:
        """Return ``policies`` unchanged (same object)."""
        return policies


@CONSTRAINTS.register("prob_floor")
class ProbFloor(Constraint):
    """Epsilon floor: ``pi <- (1 - A*eps) * pi + eps`` (Hu2).

    The result is a convex combination of ``pi`` and the uniform policy, so it
    stays on the simplex and every arm keeps probability >= ``eps``. The
    optimal arm is capped at ``1 - (A - 1) * eps``. With ``eps = 0`` the map is
    the identity.
    """

    def __init__(self, eps: float = 1e-3) -> None:
        """Store the floor ``eps`` (checked against A when applied)."""
        if eps < 0.0:
            raise ValueError("eps must be >= 0")
        self.eps = float(eps)

    def apply(self, policies: torch.Tensor) -> torch.Tensor:
        """Mix the policies with the uniform policy of weight ``A * eps``."""
        n_arms = policies.shape[-1]
        if n_arms * self.eps >= 1.0:
            raise ValueError("need n_arms * eps < 1")
        return (1.0 - n_arms * self.eps) * policies + self.eps
