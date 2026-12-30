"""Experiment logging behind a small interface (TensorBoard or nothing)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Mapping


class ExperimentLogger(ABC):
    """Receives scalar curves and the final hyper-parameter/metric pair."""

    @abstractmethod
    def log_scalars(self, step: int, scalars: Mapping[str, float]) -> None:
        """Record named scalars at ``step``."""

    @abstractmethod
    def log_hparams(
        self, hparams: Mapping[str, float | str], metrics: Mapping[str, float]
    ) -> None:
        """Record one configuration with its final metrics (HPARAMS tab)."""

    @abstractmethod
    def close(self) -> None:
        """Flush and release resources."""


class NullLogger(ExperimentLogger):
    """Discards everything."""

    def log_scalars(self, step: int, scalars: Mapping[str, float]) -> None:
        """Ignore."""

    def log_hparams(
        self, hparams: Mapping[str, float | str], metrics: Mapping[str, float]
    ) -> None:
        """Ignore."""

    def close(self) -> None:
        """Nothing to release."""


class TensorBoardLogger(ExperimentLogger):
    """Writes to a TensorBoard event directory."""

    def __init__(self, log_dir: Path) -> None:
        """Create the event writer in ``log_dir``."""
        from torch.utils.tensorboard import SummaryWriter

        log_dir.mkdir(parents=True, exist_ok=True)
        self._writer = SummaryWriter(log_dir=str(log_dir))

    def log_scalars(self, step: int, scalars: Mapping[str, float]) -> None:
        """Write each scalar under its own tag."""
        for tag, value in scalars.items():
            self._writer.add_scalar(tag, value, global_step=step)

    def log_hparams(
        self, hparams: Mapping[str, float | str], metrics: Mapping[str, float]
    ) -> None:
        """Write the HPARAMS entry."""
        self._writer.add_hparams(dict(hparams), dict(metrics), run_name=".")

    def close(self) -> None:
        """Flush events to disk."""
        self._writer.flush()
        self._writer.close()
