"""Tests of the Hu1/Hu2 tuning run path and analysis helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tune_cell_runs_with_fake_runner_and_refuses_eval_seeds():
    tune = _load("tune_e4")

    def fake(config):
        beta = config.coupling.beta
        late = config.coupling.schedule == "exp_decay"
        return {
            "f_lock": 0.0,
            "t90": 100.0 - (20.0 if late else 0.0) - beta,
            "t90_censored": 0.0,
            "regret_auc": 1.0,
        }

    cell = tune.tune_cell(
        "hu1", 0.1, 0.2, "near one", [10_000, 10_001], 5, 10, [0.05, 0.2], fake
    )
    assert cell["best_constant"] == "const_beta0.2"
    assert cell["chosen"].startswith("hu1_tau_frac")
    assert cell["chosen_beats_reference"]
    with pytest.raises(ValueError):
        tune.tune_cell("hu2", 0.1, 0.2, "near one", [0], 5, 10, [], fake)


def test_hu2_grid_primary_and_exploratory_theta():
    tune = _load("tune_e4")
    assert tune.GRIDS["hu2"]["constraint.params.eps"] == [1e-4, 1e-3]
    (_, config), *_ = tune.build_candidates("hu2x", 0.1, 0.2, "near one", [10_000])
    assert config.theta == 0.9 and config.constraint.params["eps"] == 1e-2


def test_one_sided_p_and_holm():
    analysis = _load("analyze_e4_hu")
    assert analysis.one_sided(-1.0, 0.1, 0.0) < 1e-10
    assert analysis.one_sided(0.0, 1e-12, 0.0) == pytest.approx(0.5)
    adjusted = analysis.holm([0.01, 0.04, 0.03])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06])
