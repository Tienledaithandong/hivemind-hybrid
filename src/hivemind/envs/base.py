"""Bandit environment interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from hivemind.registry import Registry


class Bandit(ABC):
    """A stationary multi-armed bandit with rewards in [0, 1].

    The environment never draws random numbers itself: callers pass the
    uniform noise, so randomness stays in :class:`hivemind.rng.RandomStreams`.
    """

    @property
    @abstractmethod
    def n_actions(self) -> int:
        """Number of arms."""

    @property
    @abstractmethod
    def optimal_action(self) -> int:
        """Index of the arm with the highest mean reward."""

    @property
    @abstractmethod
    def optimal_value(self) -> float:
        """Mean reward of the optimal arm."""

    @abstractmethod
    def pull(self, arms: torch.Tensor, uniforms: torch.Tensor) -> torch.Tensor:
        """Return rewards for ``arms`` using U[0, 1) noise of the same shape."""


ENVS: Registry[Bandit] = Registry("env")
