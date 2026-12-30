"""Step-by-step simulator behind the interactive UI.

A :class:`SimulationSession` wraps one single-run :class:`Population` and keeps
a compact :class:`Frame` for every step it has computed, so the UI can move
forward, stay at, and go *back* in time without recomputation. The algorithms
a user can pick are declared in :data:`ALGORITHMS` as small presets that only
fill in a :class:`Config`; adding one does not touch the simulation code.

Vocabulary used by the UI: a *bee* is an agent, a *nest* is a bandit arm.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping

import numpy as np
import torch

from hivemind.config import Config
from hivemind.envs.linear import PRESETS
from hivemind.factory import build_population

# Per-bee display state.
UNDECIDED, CORRECT, LOCKED_IN = 0, 1, 2
IDLE_ARM = -1  # bee has not chosen a nest yet (step 0)

MAX_BEES, MAX_NESTS, MAX_STEPS = 1000, 30, 20000


@dataclass(frozen=True)
class ParamSpec:
    """One numeric knob shown in the UI."""

    key: str
    label: str
    default: float
    minimum: float
    maximum: float
    step: float
    help: str = ""


@dataclass(frozen=True)
class Algorithm:
    """A selectable learning rule: how it fills the config, and its knobs."""

    key: str
    label: str
    group: str  # "goc" | "cai_tien" | "tham_khao"
    description: str
    params: tuple[ParamSpec, ...]
    build: Callable[[Mapping[str, float]], dict[str, Any]]
    uses_beta: bool = True


def _success(_: Mapping[str, float]) -> dict[str, Any]:
    return {"coupling": {"name": "success"}}


def _cl_only(_: Mapping[str, float]) -> dict[str, Any]:
    return {"coupling": {"name": "none"}}


def _ac1(p: Mapping[str, float]) -> dict[str, Any]:
    return {
        "coupling": {
            "name": "fermi_ema",
            "params": {"eta": p["eta"], "s": p["s"]},
        }
    }


def _ac2(p: Mapping[str, float]) -> dict[str, Any]:
    return {
        "rl": {"name": "mcl", "params": {"eta_b": p["eta_b"], "cap": p["cap"]}},
        "coupling": {"name": "success"},
    }


def _neutral(_: Mapping[str, float]) -> dict[str, Any]:
    return {"coupling": {"name": "neutral_matched"}}


def _hu1(p: Mapping[str, float]) -> dict[str, Any]:
    return {
        "coupling": {
            "name": "success",
            "schedule": "exp_decay",
            "schedule_params": {"tau_steps": p["tau"]},
        }
    }


def _hu2(p: Mapping[str, float]) -> dict[str, Any]:
    return {
        "coupling": {"name": "success"},
        "constraint": {"name": "prob_floor", "params": {"eps": p["eps"]}},
    }


ALGORITHMS: dict[str, Algorithm] = {
    a.key: a
    for a in (
        Algorithm(
            "baseline",
            "Gốc: CL + imitation theo thành công (baseline B)",
            "goc",
            "CL + sao chép policy ong khác, xác suất bằng reward của ong đó.",
            (),
            _success,
        ),
        Algorithm(
            "cl_only",
            "Gốc: Cross Learning thuần (không imitation)",
            "goc",
            "Chỉ tự học, bỏ qua beta. Dễ lock-in.",
            (),
            _cl_only,
            uses_beta=False,
        ),
        Algorithm(
            "ac1",
            "Cải tiến: Fermi imitation + EMA (Ac1)",
            "cai_tien",
            "Sao chép ong khác với xác suất sigmoid(s·(v_j − v_i)), v là EMA reward.",
            (
                ParamSpec("eta", "eta (hệ số EMA)", 0.2, 0.01, 1.0, 0.01),
                ParamSpec("s", "s (độ chọn lọc)", 30.0, 0.0, 100.0, 1.0),
            ),
            _ac1,
        ),
        Algorithm(
            "ac2",
            "Tham khảo: Maynard-CL (Ac2)",
            "tham_khao",
            "Chia reward cho baseline EMA; imitation như gốc.",
            (
                ParamSpec("eta_b", "eta_b (baseline EMA)", 0.003, 0.001, 1.0, 0.001),
                ParamSpec("cap", "cap (chặn tỉ số r/v)", 3.0, 1.0, 10.0, 0.5),
            ),
            _ac2,
        ),
        Algorithm(
            "neutral",
            "Tham khảo: imitation trung hòa (neutral_matched)",
            "tham_khao",
            "Xác suất sao chép không phụ thuộc ong được chọn. Đối chứng của H3.",
            (),
            _neutral,
        ),
        Algorithm(
            "hu1",
            "Tham khảo: beta giảm dần (Hu1, đã bị bác bỏ)",
            "tham_khao",
            "beta_t = beta · exp(−t/tau).",
            (ParamSpec("tau", "tau (bước)", 750.0, 10.0, 20000.0, 10.0),),
            _hu1,
        ),
        Algorithm(
            "hu2",
            "Tham khảo: sàn xác suất (Hu2, đã bị bác bỏ)",
            "tham_khao",
            "Mỗi bước đặt π ← (1 − Aε)π + ε.",
            (ParamSpec("eps", "eps (sàn xác suất)", 1e-4, 1e-6, 0.05, 1e-4),),
            _hu2,
        ),
    )
}

COMMON_SPECS: tuple[ParamSpec, ...] = (
    ParamSpec("n_bees", "Số ong", 100, 2, MAX_BEES, 1, "Số agent N"),
    ParamSpec("n_nests", "Số tổ", 10, 2, MAX_NESTS, 1, "Số tay bandit A"),
    ParamSpec("alpha", "alpha (tốc độ tự học)", 0.1, 0.0, 1.0, 0.01),
    ParamSpec("beta", "beta (tốc độ bắt chước)", 0.05, 0.0, 1.0, 0.005),
    ParamSpec("gap", "gap (nhiễu reward)", 0.1, 0.0, 0.1, 0.01),
    ParamSpec("theta", "theta (ngưỡng quyết định)", 0.98, 0.51, 0.999, 0.01),
    ParamSpec("seed", "Hạt giống", 0, 0, 1_000_000, 1),
    ParamSpec("max_steps", "Số bước tối đa", 1500, 1, MAX_STEPS, 50),
)


def describe() -> dict[str, Any]:
    """Return everything the UI needs to build its forms."""
    return {
        "common": [asdict(s) for s in COMMON_SPECS],
        "presets": list(PRESETS),
        "algorithms": [
            {
                "key": a.key,
                "label": a.label,
                "group": a.group,
                "description": a.description,
                "uses_beta": a.uses_beta,
                "params": [asdict(s) for s in a.params],
            }
            for a in ALGORITHMS.values()
        ],
    }


def _merge(base: dict[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    """Shallow-merge nested config fragments (one level deep)."""
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = {**base[key], **value}
        else:
            base[key] = value
    return base


def _number(values: Mapping[str, Any], spec: ParamSpec) -> float:
    """Read ``spec.key`` from ``values`` and check it against the spec range."""
    raw = values.get(spec.key, spec.default)
    try:
        number = float(raw)
    except (TypeError, ValueError) as error:
        raise ValueError(f"'{spec.label}' phải là số") from error
    if not math.isfinite(number) or not spec.minimum <= number <= spec.maximum:
        raise ValueError(
            f"'{spec.label}' phải nằm trong [{spec.minimum}, {spec.maximum}]"
        )
    return number


def build_config(
    common: Mapping[str, Any],
    algorithm: str,
    algo_params: Mapping[str, Any] | None = None,
    preset: str = "evenly spaced",
) -> Config:
    """Turn UI values into a validated single-run :class:`Config`.

    Raises:
        ValueError: with a Vietnamese message the UI shows verbatim.

    """
    if algorithm not in ALGORITHMS:
        raise ValueError(f"thuật toán không tồn tại: {algorithm}")
    if preset not in PRESETS:
        raise ValueError(f"preset không tồn tại: {preset}")
    chosen = ALGORITHMS[algorithm]
    values = {s.key: _number(common, s) for s in COMMON_SPECS}
    extra = {s.key: _number(algo_params or {}, s) for s in chosen.params}
    beta = values["beta"] if chosen.uses_beta else 0.0
    if values["alpha"] + beta > 1.0 + 1e-12:
        raise ValueError("alpha + beta phải ≤ 1 để chính sách còn là xác suất")
    data: dict[str, Any] = {
        "env": {
            "name": "linear",
            "preset": preset,
            "n_action": int(values["n_nests"]),
            "gap": values["gap"],
        },
        "population": {"runs": 1, "size": int(values["n_bees"])},
        "rl": {"name": "cl", "alpha": values["alpha"]},
        "coupling": {"beta": beta},
        "train": {"steps": int(values["max_steps"]), "horizon_c": None},
        "seed": int(values["seed"]),
        "theta": values["theta"],
    }
    try:
        config = Config.from_dict(_merge(data, chosen.build(extra)))
        build_population(config)  # surfaces rule-specific errors early
    except (ValueError, TypeError) as error:
        raise ValueError(str(error)) from error
    return config


def nest_qualities(config: Config) -> list[float]:
    """Return the true mean reward of every nest (for display only)."""
    start, stop = PRESETS[config.env.preset]
    return [float(q) for q in np.linspace(start, stop, config.env.n_action)]


@dataclass(frozen=True)
class Frame:
    """Everything the UI draws for one step."""

    step: int
    arms: list[int]
    states: list[int]
    nest_counts: list[int]
    mean_policy: list[float]
    p_opt: float
    f_ok: float
    f_lock: float
    f_undec: float
    mean_reward: float
    t90: int | None = field(default=None)


class SimulationSession:
    """One population stepped on demand, with a rewindable history."""

    def __init__(self, config: Config) -> None:
        """Build the population and the step-0 frame."""
        self.config = config
        self.population = build_population(config)
        self.max_steps = config.resolved_steps()
        self._optimal = self.population.env.optimal_action
        self._n_nests = config.env.n_action
        self._last_arms: torch.Tensor | None = None
        self._wrap_arm_sampling()
        self._t90: int | None = None
        self._frames: list[Frame] = [self._make_frame(0, None)]
        self._cursor = 0

    def _wrap_arm_sampling(self) -> None:
        """Record the arms drawn in each step (the population does not return them)."""
        original = self.population.sample_arms

        def recording() -> torch.Tensor:
            arms = original()
            self._last_arms = arms
            return arms

        self.population.sample_arms = recording

    def _make_frame(self, step: int, rewards: torch.Tensor | None) -> Frame:
        policies = self.population.policies[0]
        top, best = policies.max(dim=-1)
        decided = top > self.config.theta
        correct = decided & (best == self._optimal)
        locked = decided & ~correct
        states = torch.zeros_like(best)
        states[correct] = CORRECT
        states[locked] = LOCKED_IN
        if self._last_arms is None or rewards is None:
            arms = torch.full_like(best, IDLE_ARM)
            mean_reward = 0.0
        else:
            arms = self._last_arms[0]
            mean_reward = float(rewards.mean())
        counts = torch.bincount(arms[arms >= 0], minlength=self._n_nests)
        p_opt = float(policies[:, self._optimal].mean())
        if self._t90 is None and p_opt > 0.9:
            self._t90 = step
        return Frame(
            step=step,
            arms=arms.tolist(),
            states=states.tolist(),
            nest_counts=counts.tolist(),
            mean_policy=policies.mean(dim=0).tolist(),
            p_opt=p_opt,
            f_ok=float(correct.float().mean()),
            f_lock=float(locked.float().mean()),
            f_undec=float((~decided).float().mean()),
            mean_reward=mean_reward,
            t90=self._t90,
        )

    @property
    def frame(self) -> Frame:
        """The frame at the current position."""
        return self._frames[self._cursor]

    @property
    def finished(self) -> bool:
        """True when the cursor is at the last allowed step."""
        return self._cursor >= self.max_steps

    @property
    def can_go_back(self) -> bool:
        """True when there is an earlier step to return to."""
        return self._cursor > 0

    def forward(self) -> Frame:
        """Advance one step (replaying a stored frame after a rewind)."""
        if self.finished:
            return self.frame
        if self._cursor + 1 < len(self._frames):
            self._cursor += 1
            return self.frame
        step = self._cursor
        with torch.no_grad():
            rewards = self.population.step(step)
        self._frames.append(self._make_frame(step + 1, rewards))
        self._cursor += 1
        return self.frame

    def back(self) -> Frame:
        """Go one step back; stays at step 0."""
        if self._cursor > 0:
            self._cursor -= 1
        return self.frame
