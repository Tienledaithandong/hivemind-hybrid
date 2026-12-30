"""Linear bandit: reward ~ U(q* - gap, q* + gap)."""

from __future__ import annotations

import numpy as np
import torch

from hivemind.envs.base import ENVS, Bandit

# (start, stop) of the evenly spaced mean rewards, as in the original code.
PRESETS: dict[str, tuple[float, float]] = {
    "near zero": (0.1, 0.4),
    "evenly spaced": (0.4, 0.7),
    "near one": (0.6, 0.9),
}


@ENVS.register("linear")
class LinearBandit(Bandit):
    """Arms with evenly spaced means and uniform reward noise."""

    def __init__(
        self,
        preset: str = "evenly spaced",
        n_action: int = 10,
        gap: float = 0.1,
        device: str | torch.device = "cpu",
    ) -> None:
        """Build the bandit; raises if rewards could leave [0, 1]."""
        if preset not in PRESETS:
            raise ValueError(f"unknown preset '{preset}'; use {sorted(PRESETS)}")
        start, stop = PRESETS[preset]
        if start - gap < 0.0 or stop + gap > 1.0:
            raise ValueError(
                f"gap={gap} lets rewards leave [0, 1] for preset '{preset}'"
            )
        self._q_star = np.linspace(start, stop, n_action)
        self._gap = float(gap)
        self._q_th = torch.tensor(self._q_star, dtype=torch.float32, device=device)

    @property
    def n_actions(self) -> int:
        """Number of arms."""
        return len(self._q_star)

    @property
    def optimal_action(self) -> int:
        """Index of the arm with the highest mean reward."""
        return int(np.argmax(self._q_star))

    @property
    def optimal_value(self) -> float:
        """Mean reward of the optimal arm."""
        return float(np.max(self._q_star))

    def pull(self, arms: torch.Tensor, uniforms: torch.Tensor) -> torch.Tensor:
        """Return ``q*[arm] + gap * (2u - 1)`` for every entry of ``arms``."""
        return self._q_th[arms] + self._gap * (2.0 * uniforms - 1.0)
