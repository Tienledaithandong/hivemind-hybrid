import json

import numpy as np
import pytest
import torch

from hivemind import metrics
from hivemind.experiments import expand
from hivemind.io import ResultStore
from hivemind.runner import run_config
from hivemind.stats import bootstrap_ci
from hivemind.tracking import TensorBoardLogger


def test_classify_agents_three_way_split():
    policies = torch.tensor(
        [
            [
                [0.99, 0.005, 0.005],  # decided, optimal (arm 0)
                [0.005, 0.99, 0.005],  # decided, wrong
                [0.5, 0.3, 0.2],  # undecided
                [0.4, 0.4, 0.2],  # undecided
            ]
        ]
    )
    shares = metrics.classify_agents(policies, optimal=0, theta=0.98)
    assert shares.ok.item() == 0.25
    assert shares.lock.item() == 0.25
    assert shares.undecided.item() == 0.5


def test_first_crossing_and_censoring():
    curve = torch.tensor([[0.1, 0.5, 0.95, 0.99], [0.1, 0.2, 0.3, 0.4]])
    steps, censored = metrics.first_crossing(curve, 0.9)
    assert steps.tolist() == [2, 4]
    assert censored.tolist() == [False, True]


def test_regret_auc():
    rewards = torch.tensor([[0.5, 0.7]])
    assert metrics.regret_auc(rewards, 0.7).item() == pytest.approx(0.2, abs=1e-6)


def test_bootstrap_ci_brackets_the_mean_and_shrinks_with_n():
    rng = np.random.default_rng(0)
    small = bootstrap_ci(rng.normal(size=20))
    large = bootstrap_ci(rng.normal(size=2000))
    assert small[1] <= small[0] <= small[2]
    assert (large[2] - large[1]) < (small[2] - small[1])


def test_grid_expansion_skips_invalid_alpha_beta_and_names_are_unique():
    spec = {
        "exp_id": "t",
        "base": {"train": {"steps": 5, "horizon_c": None}},
        "grid": {"rl.alpha": [0.1, 0.9], "coupling.beta": [0.0, 0.5]},
    }
    experiment = expand(spec)
    names = {r.name for r in experiment.runs}
    assert names == {"alpha0.1_beta0", "alpha0.1_beta0.5", "alpha0.9_beta0"}


def test_end_to_end_run_saves_results_and_tensorboard(tmp_path, small_config):
    logger = TensorBoardLogger(tmp_path / "tb")
    result = run_config(small_config, logger)
    store = ResultStore(tmp_path / "results")
    directory = store.run_dir("unit", "case", small_config)
    assert not store.is_done(directory)
    store.save(directory, "case", small_config, result)
    assert store.is_done(directory)

    for name in (
        "config.yaml",
        "meta.json",
        "metrics.json",
        "per_run.npz",
        "curves.npz",
    ):
        assert (directory / name).exists()
    saved = json.loads((directory / "metrics.json").read_text())
    assert saved["hash"] == small_config.hash()
    assert result.summary["max_simplex_error"] < 1e-4
    assert list((tmp_path / "tb").glob("events.out.tfevents.*"))
    assert store.write_summary("unit").exists()


def test_rerun_with_same_seed_gives_identical_metrics(small_config):
    first = run_config(small_config)
    second = run_config(small_config)
    assert np.array_equal(first.per_run["p_opt_final"], second.per_run["p_opt_final"])
