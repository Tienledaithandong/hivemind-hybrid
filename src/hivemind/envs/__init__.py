"""Bandit environments."""

from hivemind.envs.base import ENVS, Bandit
from hivemind.envs.linear import LinearBandit

__all__ = ["ENVS", "Bandit", "LinearBandit"]
