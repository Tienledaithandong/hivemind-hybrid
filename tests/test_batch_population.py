import dataclasses

import pytest
import torch

from hivemind.batch_population import BatchPopulation
from hivemind.config import Config
from hivemind.envs import LinearBandit
from hivemind.factory import build_population
from hivemind.rng import RandomStreams


def _batch_config(batch: int, **overrides) -> Config:
    data = {
        "population": {"runs": 5, "size": 8, "kind": "batch", "batch": batch},
        "coupling": {"name": "none", "beta": 0.0},
        "train": {"steps": 40, "horizon_c": None},
        "seed": 2,
    }
    data.update(overrides)
    return Config.from_dict(data)


def test_batch_one_equals_plain_cross_learning_step_by_step():
    batch = build_population(_batch_config(1))
    plain_config = Config.from_dict(
        {
            "population": {"runs": 5, "size": 8},
            "coupling": {"name": "none", "beta": 0.0},
            "train": {"steps": 40, "horizon_c": None},
            "seed": 2,
        }
    )
    plain = build_population(plain_config)
    for t in range(40):
        batch.step(t)
        plain.step(t)
    assert torch.allclose(batch.policies, plain.policies, atol=1e-5)


def test_simplex_is_preserved_for_large_alpha_and_batch():
    config = _batch_config(16, rl={"name": "cl", "alpha": 1.0})
    population = build_population(config)
    for t in range(60):
        population.step(t)
    policies = population.policies
    assert (policies >= -1e-6).all()
    assert torch.allclose(policies.sum(-1), torch.ones(5, 8), atol=1e-5)


def _one_step_changes(batch: int, agents: int = 40_000) -> torch.Tensor:
    env = LinearBandit()
    population = BatchPopulation(
        1, agents, env, alpha=0.2, batch=batch, streams=RandomStreams(7)
    )
    pi = torch.tensor([0.05, 0.05, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2])
    population.policies = pi.expand(1, agents, 10).clone()
    population.step(0)
    return (population.policies - pi).squeeze(0)


@pytest.mark.parametrize("batch", [1, 4])
def test_mean_update_matches_the_cross_learning_drift_and_variance_shrinks(batch):
    env = LinearBandit()
    pi = torch.tensor([0.05, 0.05, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2])
    q = torch.tensor(env._q_star, dtype=torch.float32)
    # E[r (e_a - pi)] = pi * q - (pi . q) * pi  (rewards have mean q_a)
    drift = 0.2 * (pi * q - (pi @ q) * pi)
    change = _one_step_changes(batch)
    sem = change.std(dim=0) / change.shape[0] ** 0.5
    assert ((change.mean(dim=0) - drift).abs() < 4 * sem).all()
    if batch == 4:
        single = _one_step_changes(1)
        ratio = change.var(dim=0) / single.var(dim=0)
        assert ratio.mean().item() == pytest.approx(0.25, rel=0.1)


def test_config_validation_and_hash_of_existing_configs_is_unchanged():
    with pytest.raises(ValueError):
        Config.from_dict({"population": {"batch": 4}})
    with pytest.raises(ValueError):
        Config.from_dict({"population": {"kind": "batch"}, "coupling": {"beta": 0.1}})
    with pytest.raises(ValueError):
        Config.from_dict({"population": {"kind": "other"}})
    base = Config.from_dict({"train": {"steps": 10, "horizon_c": None}})
    batch = dataclasses.replace(
        base,
        population=dataclasses.replace(base.population, kind="batch", batch=2),
        coupling=dataclasses.replace(base.coupling, beta=0.0),
    )
    assert batch.hash() != base.hash()
