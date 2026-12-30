"""Typed, validated experiment configuration."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Mapping

POPULATION_KINDS = ("coupled", "batch")


def _build(cls: type, data: Mapping[str, Any], where: str) -> Any:
    """Instantiate dataclass ``cls`` from ``data``, rejecting unknown keys."""
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown keys in '{where}': {sorted(unknown)}")
    return cls(**data)


@dataclass(frozen=True)
class EnvConfig:
    """Which bandit to build."""

    name: str = "linear"
    preset: str = "evenly spaced"
    n_action: int = 10
    gap: float = 0.1


@dataclass(frozen=True)
class PopulationConfig:
    """``runs`` independent populations of ``size`` agents each.

    ``kind`` selects the dynamics: ``coupled`` is the baseline population with
    imitation; ``batch`` is the P-CL calibration reference of E2, where each
    agent updates with the mean of ``batch`` independent samples per step and
    agents never interact.
    """

    runs: int = 200
    size: int = 200
    kind: str = "coupled"
    batch: int = 1


@dataclass(frozen=True)
class RLConfig:
    """Individual learning rule."""

    name: str = "cl"
    alpha: float = 0.1
    params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class CouplingConfig:
    """Imitation coupling rule, partner topology and strength schedule."""

    name: str = "success"
    beta: float = 0.0
    partners: str = "complete"
    schedule: str = "constant"
    params: dict = field(default_factory=dict)
    schedule_params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ConstraintConfig:
    """Optional projection applied to every policy after each step (Hu2)."""

    name: str = "none"
    params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class TrainConfig:
    """Run length: explicit ``steps`` or ``ceil(horizon_c / alpha)``."""

    steps: int | None = None
    horizon_c: float | None = 150.0
    log_every: int = 50


@dataclass(frozen=True)
class Config:
    """Everything needed to reproduce one run of the simulator."""

    env: EnvConfig = field(default_factory=EnvConfig)
    population: PopulationConfig = field(default_factory=PopulationConfig)
    rl: RLConfig = field(default_factory=RLConfig)
    coupling: CouplingConfig = field(default_factory=CouplingConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    constraint: ConstraintConfig = field(default_factory=ConstraintConfig)
    seed: int = 0
    theta: float = 0.98
    device: str = "cpu"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Config":
        """Build from a nested mapping (e.g. parsed YAML), strictly."""
        parts = {
            "env": EnvConfig,
            "population": PopulationConfig,
            "rl": RLConfig,
            "coupling": CouplingConfig,
            "train": TrainConfig,
            "constraint": ConstraintConfig,
        }
        known = set(parts) | {"seed", "theta", "device"}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown top-level keys: {sorted(unknown)}")
        kwargs: dict[str, Any] = {
            key: _build(sub, data.get(key, {}), key) for key, sub in parts.items()
        }
        for key in ("seed", "theta", "device"):
            if key in data:
                kwargs[key] = data[key]
        config = cls(**kwargs)
        config.validate()
        return config

    def to_dict(self) -> dict[str, Any]:
        """Return a plain nested dict."""
        return asdict(self)

    def validate(self) -> None:
        """Raise ``ValueError`` for settings that make a run meaningless."""
        if self.population.runs < 1 or self.population.size < 1:
            raise ValueError("population.runs and population.size must be >= 1")
        if not 0.0 <= self.rl.alpha <= 1.0:
            raise ValueError("rl.alpha must be in [0, 1]")
        if not 0.0 <= self.coupling.beta <= 1.0:
            raise ValueError("coupling.beta must be in [0, 1]")
        if self.rl.alpha + self.coupling.beta > 1.0 + 1e-12:
            raise ValueError(
                "alpha + beta must be <= 1 to keep policies on the simplex"
            )
        if self.population.kind not in POPULATION_KINDS:
            raise ValueError(
                f"population.kind must be one of {sorted(POPULATION_KINDS)}"
            )
        if self.population.batch < 1:
            raise ValueError("population.batch must be >= 1")
        if self.population.kind == "coupled" and self.population.batch != 1:
            raise ValueError("population.batch > 1 needs population.kind: batch")
        if self.population.kind == "batch":
            if self.coupling.beta != 0.0:
                raise ValueError("population.kind: batch has no coupling (beta=0)")
            if self.rl.name != "cl":
                raise ValueError("population.kind: batch is defined for rl 'cl'")
        if not 0.5 < self.theta < 1.0:
            raise ValueError("theta must be in (0.5, 1)")
        if (self.train.steps is None) == (self.train.horizon_c is None):
            raise ValueError("set exactly one of train.steps and train.horizon_c")
        if self.train.steps is None and self.rl.alpha <= 0.0:
            raise ValueError("horizon_c needs alpha > 0; set train.steps instead")

    def resolved_steps(self) -> int:
        """Return the number of simulation steps."""
        if self.train.steps is not None:
            return int(self.train.steps)
        return int(math.ceil(self.train.horizon_c / self.rl.alpha))

    def hash(self) -> str:
        """Stable id of everything that affects results (not device/logging)."""
        payload = self.to_dict()
        payload.pop("device")
        payload["train"].pop("log_every")
        # Fields added after E0-E3 are dropped when unset so old hashes persist.
        if not payload["coupling"]["schedule_params"]:
            payload["coupling"].pop("schedule_params")
        if payload["constraint"] == asdict(ConstraintConfig()):
            payload.pop("constraint")
        payload["train"] = {"steps": self.resolved_steps()}
        if self.population.kind == "coupled":
            # Fields added for E2; omitted so earlier configs keep their hash.
            payload["population"].pop("kind")
            payload["population"].pop("batch")
        text = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha1(text.encode()).hexdigest()
