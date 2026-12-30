"""Load an experiment file and expand it into concrete configurations.

An experiment YAML has the shape::

    exp_id: e0_reproduce
    description: ...
    base: {env: {...}, rl: {...}, ...}      # defaults for every run
    grid: {rl.alpha: [0.1, 0.2], coupling.beta: [0.0, 0.5]}   # cartesian product
    cases:                                   # and/or explicit overrides
      - {name: pure_imitation, set: {rl.alpha: 0.0}}
    reference: {...}                         # free-form, used by check scripts
"""

from __future__ import annotations

import copy
import itertools
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from hivemind.config import Config

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class NamedConfig:
    """A configuration with a human-readable name."""

    name: str
    config: Config


@dataclass(frozen=True)
class Experiment:
    """A named set of configurations plus optional reference data."""

    exp_id: str
    description: str
    runs: list[NamedConfig]
    reference: dict[str, Any]


def _set_dotted(data: dict[str, Any], key: str, value: Any) -> None:
    """Set ``data['a']['b'] = value`` for ``key='a.b'``."""
    *parents, leaf = key.split(".")
    node = data
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = value


def _format(value: Any) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def _make(base: dict, overrides: dict, name: str) -> NamedConfig | None:
    data = copy.deepcopy(base)
    for key, value in overrides.items():
        _set_dotted(data, key, value)
    try:
        return NamedConfig(name, Config.from_dict(data))
    except ValueError as error:
        if "alpha + beta" in str(error):
            LOGGER.info("skip %s: %s", name, error)
            return None
        raise


def expand(spec: dict[str, Any]) -> Experiment:
    """Expand a parsed experiment spec into :class:`NamedConfig` objects."""
    base = spec.get("base", {})
    runs: list[NamedConfig] = []

    grid = spec.get("grid", {})
    if grid:
        keys = list(grid)
        for values in itertools.product(*(grid[k] for k in keys)):
            overrides = dict(zip(keys, values))
            name = "_".join(
                f"{key.split('.')[-1]}{_format(val)}" for key, val in overrides.items()
            )
            item = _make(base, overrides, name)
            if item is not None:
                runs.append(item)

    for case in spec.get("cases", []):
        item = _make(base, case.get("set", {}), case["name"])
        if item is not None:
            runs.append(item)

    if not runs:
        raise ValueError("experiment expands to zero configurations")
    names = [r.name for r in runs]
    if len(set(names)) != len(names):
        raise ValueError("duplicate configuration names in experiment")
    return Experiment(
        exp_id=spec["exp_id"],
        description=spec.get("description", ""),
        runs=runs,
        reference=spec.get("reference", {}),
    )


def load_experiment(path: Path) -> Experiment:
    """Read and expand the experiment file at ``path``."""
    with open(path, encoding="utf-8") as handle:
        return expand(yaml.safe_load(handle))
