"""Tests of the rate-matched control ``constant_rate`` (Ac1, H4)."""

import pytest
import torch

from hivemind.config import Config
from hivemind.coupling import COUPLINGS, ConstantRateCoupling, FermiEMACoupling
from hivemind.factory import build_population


def test_registered():
    assert "constant_rate" in COUPLINGS.names()


def test_constant_and_independent_of_rewards_and_partner():
    rule = ConstantRateCoupling(p=0.3)
    rewards = torch.tensor([[0.1, 0.5, 0.9], [0.2, 0.2, 0.8]])
    a = rule.copy_probability(rewards, torch.tensor([[2, 0, 1], [1, 2, 0]]))
    b = rule.copy_probability(rewards * 0, torch.tensor([[1, 1, 1], [0, 0, 0]]))
    assert torch.allclose(a, torch.full((2, 3), 0.3)) and torch.equal(a, b)


def test_default_matches_fermi_with_zero_selection():
    rewards = torch.rand(3, 8)
    partners = torch.randint(0, 8, (3, 8))
    fermi = FermiEMACoupling(eta=0.1, s=0.0).copy_probability(rewards, partners)
    const = ConstantRateCoupling().copy_probability(rewards, partners)
    assert torch.allclose(fermi, const)


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_invalid_probability_rejected(bad):
    with pytest.raises(ValueError):
        ConstantRateCoupling(p=bad)


def test_population_stays_on_simplex():
    config = Config.from_dict(
        {
            "population": {"runs": 4, "size": 10},
            "rl": {"alpha": 0.2},
            "coupling": {"name": "constant_rate", "beta": 0.5, "params": {"p": 0.5}},
            "train": {"steps": 30, "horizon_c": None},
        }
    )
    population = build_population(config)
    for t in range(30):
        population.step(t)
    assert (population.policies.sum(-1) - 1).abs().max().item() < 1e-4
