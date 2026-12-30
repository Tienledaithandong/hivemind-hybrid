"""Named random streams that enable common random numbers (CRN).

Every source of randomness (reward noise, arm sampling, partner choice,
imitation coin) has its own generator seeded from ``(seed, stream name)``.
Two runs with the same seed and population shape therefore see identical
draws per stream, even when their *rules* differ. That makes paired
comparisons between rules far less noisy.
"""

from __future__ import annotations

import zlib

import numpy as np
import torch


class RandomStreams:
    """A bag of independent, reproducible uniform streams."""

    def __init__(self, seed: int, device: str | torch.device = "cpu") -> None:
        """Create streams for ``seed`` on ``device``."""
        self._seed = int(seed)
        self._device = torch.device(device)
        self._generators: dict[str, torch.Generator] = {}

    def _generator(self, name: str) -> torch.Generator:
        if name not in self._generators:
            sequence = np.random.SeedSequence([self._seed, zlib.crc32(name.encode())])
            generator = torch.Generator(device=self._device)
            generator.manual_seed(int(sequence.generate_state(1, np.uint64)[0]))
            self._generators[name] = generator
        return self._generators[name]

    def uniform(self, name: str, shape: tuple[int, ...]) -> torch.Tensor:
        """Draw U[0, 1) samples of ``shape`` from the stream ``name``."""
        return torch.rand(shape, generator=self._generator(name), device=self._device)
