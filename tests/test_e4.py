import importlib.util
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from hivemind.config import Config
from hivemind.constraints import CONSTRAINTS, ProbFloor
from hivemind.coupling import ExpDecaySchedule, FermiEMACoupling
from hivemind.coupling.base import SCHEDULES
from hivemind.factory import build_population
from hivemind.learners import CrossLearning, MaynardCrossLearning
from hivemind.runner import run_config

ROOT = Path(__file__).resolve().parents[1]


def _cfg(steps=60, **sections) -> Config:
    data = {
        "population": {"runs": 6, "size": 10},
        "rl": {"alpha": 0.1},
        "coupling": {"name": "success", "beta": 0.2},
        "train": {"steps": steps, "horizon_c": None},
        "seed": 2,
    }
    for key, value in sections.items():
        data[key] = {**data.get(key, {}), **value}
    return Config.from_dict(data)


def _run(config):
    pop = build_population(config)
    for t in range(config.resolved_steps()):
        pop.step(t)
    return pop


def _assert_simplex(policies):
    assert torch.allclose(policies.sum(-1), torch.ones(policies.shape[:-1]), atol=1e-4)
    assert policies.min() >= 0.0


# ---- hashes -------------------------------------------------------------


def test_default_config_hash_unchanged():
    # value produced by the code before the E4 fields were added
    assert Config().hash() == "764a2a7bef9357aba3585687a3ab79c860eb09d2"


def test_new_fields_change_hash_only_when_set():
    base = _cfg()
    assert replace(base).hash() == base.hash()
    assert _cfg(constraint={"name": "prob_floor", "params": {"eps": 0.01}}).hash() != (
        base.hash()
    )
    assert _cfg(coupling={"schedule_params": {"tau_steps": 5}}).hash() != base.hash()


# ---- Hu1 ----------------------------------------------------------------


def test_exp_decay_values_and_maximum():
    sched = ExpDecaySchedule(0.5, horizon=1000, tau_frac=0.2)
    assert sched.tau == pytest.approx(200.0)
    assert sched(0) == pytest.approx(0.5)
    assert sched(200) == pytest.approx(0.5 / math.e)
    assert sched.maximum() == 0.5
    assert all(sched(t) <= sched.maximum() for t in range(0, 1000, 50))
    assert ExpDecaySchedule(0.5, tau_steps=10).tau == 10.0
    assert "exp_decay" in SCHEDULES.names()


def test_exp_decay_requires_exactly_one_tau():
    with pytest.raises(ValueError):
        ExpDecaySchedule(0.5, horizon=10)
    with pytest.raises(ValueError):
        ExpDecaySchedule(0.5, horizon=10, tau_frac=0.1, tau_steps=3)
    with pytest.raises(ValueError):
        ExpDecaySchedule(0.5, tau_frac=0.1)


def test_exp_decay_huge_tau_equals_constant_beta():
    const = _run(_cfg())
    decay = _run(
        _cfg(coupling={"schedule": "exp_decay", "schedule_params": {"tau_steps": 1e12}})
    )
    assert torch.allclose(const.policies, decay.policies, atol=1e-6)


def test_population_uses_schedule_and_rejects_alpha_beta_over_one():
    sched = {"schedule": "exp_decay", "schedule_params": {"tau_frac": 0.3}}
    config = _cfg(rl={"alpha": 0.5}, coupling={"beta": 0.5, **sched})
    pop = _run(config)
    _assert_simplex(pop.policies)
    assert pop.beta(30) < pop.beta(0) == 0.5
    bad = replace(config, coupling=replace(config.coupling, beta=0.6))
    with pytest.raises(ValueError):
        build_population(bad)


# ---- Hu2 ----------------------------------------------------------------


def test_prob_floor_simplex_floor_and_cap():
    floor = ProbFloor(0.01)
    pi = torch.zeros(2, 3, 10)
    pi[..., 0] = 1.0
    out = floor.apply(pi)
    _assert_simplex(out)
    assert out.min().item() == pytest.approx(0.01)
    assert out.max().item() == pytest.approx(1 - 9 * 0.01)


def test_prob_floor_eps_zero_is_identical_run():
    base = _run(_cfg())
    zero = _run(_cfg(constraint={"name": "prob_floor", "params": {"eps": 0.0}}))
    assert torch.equal(base.policies, zero.policies)


def test_prob_floor_in_population_keeps_floor_and_rejects_big_eps():
    pop = _run(
        _cfg(steps=300, constraint={"name": "prob_floor", "params": {"eps": 0.01}})
    )
    _assert_simplex(pop.policies)
    assert pop.policies.min().item() >= 0.01 - 1e-7
    with pytest.raises(ValueError):
        ProbFloor(0.1).apply(torch.full((1, 1, 10), 0.1))
    with pytest.raises(ValueError):
        ProbFloor(-1.0)
    assert "none" in CONSTRAINTS.names()


# ---- Ac1 ----------------------------------------------------------------


def test_fermi_probabilities_in_unit_interval_and_s0_is_half():
    partners = torch.tensor([[1, 0, 0]])
    rule = FermiEMACoupling(eta=0.1, s=0.0)
    rewards = torch.tensor([[0.1, 0.9, 0.5]])
    rule.observe(rewards)
    probs = rule.copy_probability(rewards, partners)
    assert torch.allclose(probs, torch.full_like(probs, 0.5))
    strong = FermiEMACoupling(eta=0.1, s=50.0)
    strong.observe(rewards)
    probs = strong.copy_probability(rewards, partners)
    assert probs.min() >= 0.0 and probs.max() <= 1.0
    assert probs[0, 0] > 0.99 and probs[0, 1] < 0.01  # copy the better partner


def test_fermi_value_init_and_ema_update():
    rule = FermiEMACoupling(eta=0.25, s=1.0)
    first, second = torch.tensor([[0.2, 0.6]]), torch.tensor([[0.6, 0.2]])
    rule.observe(first)
    assert torch.equal(rule.values, first)
    rule.observe(second)
    assert torch.allclose(rule.values, 0.75 * first + 0.25 * second)


def test_fermi_eta_one_uses_previous_rewards_only():
    rule = FermiEMACoupling(eta=1.0, s=4.0)
    prev, now = torch.tensor([[0.2, 0.8]]), torch.tensor([[0.9, 0.1]])
    partners = torch.tensor([[1, 0]])
    rule.observe(prev)
    rule.observe(now)
    expect = torch.sigmoid(4.0 * (now.gather(1, partners) - now))
    assert torch.allclose(rule.copy_probability(now, partners), expect)


def test_fermi_before_first_observation_uses_current_rewards():
    rule = FermiEMACoupling(eta=0.1, s=2.0)
    rewards, partners = torch.tensor([[0.3, 0.7]]), torch.tensor([[1, 0]])
    expect = torch.sigmoid(2.0 * (rewards.gather(1, partners) - rewards))
    assert torch.allclose(rule.copy_probability(rewards, partners), expect)


def test_fermi_population_keeps_simplex_and_rejects_bad_params():
    pop = _run(
        _cfg(steps=200, coupling={"name": "fermi_ema", "params": {"eta": 0.1, "s": 20}})
    )
    _assert_simplex(pop.policies)
    for bad in ({"eta": 0.0}, {"eta": 1.5}, {"s": -1.0}):
        with pytest.raises(ValueError):
            FermiEMACoupling(**bad)


# ---- Ac2 ----------------------------------------------------------------


def _delta_inputs():
    pi = torch.full((2, 3, 4), 0.25)
    arms = torch.tensor([[0, 1, 2], [3, 0, 1]])
    return pi, arms


def test_mcl_with_unit_baseline_equals_cross_learning():
    pi, arms = _delta_inputs()
    rewards = torch.full((2, 3), 0.5)
    rule = MaynardCrossLearning(eta_b=0.01, cap=1e6)
    rule.baseline = torch.ones(2, 3)  # skip the first-reward initialisation
    rule.eta_b = 1e-12  # keep baseline at 1
    ours = rule.delta(pi, arms, rewards, 0.1)
    assert torch.allclose(ours, CrossLearning().delta(pi, arms, rewards, 0.1))


def test_mcl_first_step_ratio_is_one_and_baseline_ema():
    pi, arms = _delta_inputs()
    rule = MaynardCrossLearning(eta_b=0.5)
    r1 = torch.full((2, 3), 0.4)
    d1 = rule.delta(pi, arms, r1, 0.1)
    assert torch.allclose(d1, 0.1 * (torch.nn.functional.one_hot(arms, 4) - pi))
    rule.delta(pi, arms, torch.full((2, 3), 0.8), 0.1)
    assert torch.allclose(rule.baseline, torch.full((2, 3), 0.6))


def test_mcl_guards_zero_baseline_and_caps_step():
    pi, arms = _delta_inputs()
    rule = MaynardCrossLearning(eta_b=0.01, cap=5.0)
    rule.delta(pi, arms, torch.zeros(2, 3), 0.1)  # first reward 0 -> floor
    huge = rule.delta(pi, arms, torch.ones(2, 3), 0.1)
    assert torch.isfinite(huge).all()
    onehot = torch.nn.functional.one_hot(arms, 4).float()
    c = (huge / (onehot - pi)).abs().amax()  # per-agent step <= alpha * cap
    assert c.item() <= 0.1 * 5.0 + 1e-6
    assert rule.max_step(0.1) == pytest.approx(0.5)


def test_mcl_population_stays_on_simplex_in_extreme_regime():
    # tiny baseline rate + near-zero rewards make r / v_hat spike: the cap holds
    config = _cfg(
        steps=300,
        env={"preset": "near zero"},
        rl={"name": "mcl", "alpha": 0.2, "params": {"cap": 4.0}},
        coupling={"beta": 0.2},
    )
    pop = _run(config)
    _assert_simplex(pop.policies)


def test_population_rejects_mcl_step_plus_beta_over_one():
    config = _cfg(
        rl={"name": "mcl", "alpha": 0.2, "params": {"cap": 5.0}},
        coupling={"beta": 0.2},
    )  # 0.2 * 5 + 0.2 > 1
    with pytest.raises(ValueError):
        build_population(config)


def test_mcl_rejects_bad_params():
    for bad in ({"eta_b": 0.0}, {"cap": 0.0}, {"v_floor": 0.0}):
        with pytest.raises(ValueError):
            MaynardCrossLearning(**bad)


# ---- smoke through the runner ------------------------------------------


@pytest.mark.parametrize(
    "sections",
    [
        {
            "coupling": {
                "schedule": "exp_decay",
                "beta": 0.5,
                "schedule_params": {"tau_frac": 0.2},
            }
        },
        {"constraint": {"name": "prob_floor", "params": {"eps": 0.01}}},
        {"coupling": {"name": "fermi_ema", "params": {"eta": 0.05, "s": 10.0}}},
        {"rl": {"name": "mcl", "params": {"cap": 5.0}}},
    ],
)
def test_runner_smoke(sections):
    result = run_config(_cfg(steps=40, **sections))
    assert result.summary["max_simplex_error"] < 1e-4


# ---- tuning script ------------------------------------------------------


def _load_tune():
    spec = importlib.util.spec_from_file_location(
        "tune_e4", ROOT / "scripts" / "tune_e4.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tune_refuses_evaluation_seeds():
    tune = _load_tune()
    for seeds in ([0], [199], [10_000, 9_999], [5]):
        with pytest.raises(ValueError):
            tune.check_tuning_seeds(seeds)
        with pytest.raises(ValueError):
            tune.build_candidates("ac1", 0.1, 0.2, "evenly spaced", seeds)
    with pytest.raises(ValueError):
        tune.main(
            [
                "--idea",
                "ac1",
                "--alpha",
                "0.1",
                "--beta",
                "0.2",
                "--seeds",
                "7",
                "--dry-run",
            ]
        )
    assert tune.check_tuning_seeds([10_000, 10_001]) == [10_000, 10_001]


def test_tune_grids_build_valid_configs():
    tune = _load_tune()
    for idea in tune.GRIDS:
        configs = tune.build_candidates(idea, 0.1, 0.2, "evenly spaced", [10_000])
        assert configs and all(c.seed >= 10_000 for _, c in configs)
        build_population(replace(configs[0][1], device="cpu"))
    best = tune.select_best(
        {"a": {"f_lock": 0.1, "t90": 5}, "b": {"f_lock": 0.5, "t90": 1}}, 0.1
    )
    assert best == "a"
