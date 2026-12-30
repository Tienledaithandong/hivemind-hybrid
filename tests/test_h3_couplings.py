"""Tests of the H3 control rules ``neutral_matched`` and ``anti``."""

import pytest
import torch

from hivemind.config import Config
from hivemind.coupling import COUPLINGS, AntiCoupling, NeutralMatchedCoupling
from hivemind.factory import build_population

RULES = ("success", "neutral_matched", "anti")


def _config(rule: str) -> Config:
    return Config.from_dict(
        {
            "population": {"runs": 6, "size": 10},
            "rl": {"alpha": 0.2},
            "coupling": {"name": rule, "beta": 0.5},
            "train": {"steps": 40, "horizon_c": None},
            "seed": 5,
        }
    )


def test_rules_are_registered():
    for name in ("neutral_matched", "anti"):
        assert name in COUPLINGS.names()


def test_neutral_matched_is_population_mean_independent_of_partner():
    rewards = torch.tensor([[0.1, 0.5, 0.9], [0.2, 0.2, 0.8]])
    rule = NeutralMatchedCoupling()
    a = rule.copy_probability(rewards, torch.tensor([[2, 0, 1], [1, 2, 0]]))
    b = rule.copy_probability(rewards, torch.tensor([[1, 1, 1], [0, 0, 0]]))
    expected = torch.tensor([[0.5] * 3, [0.4] * 3])
    assert torch.allclose(a, expected) and torch.allclose(b, expected)


def test_anti_is_one_minus_partner_reward():
    rewards = torch.tensor([[0.1, 0.5, 0.9]])
    partners = torch.tensor([[2, 0, 1]])
    out = AntiCoupling().copy_probability(rewards, partners)
    assert torch.allclose(out, torch.tensor([[0.1, 0.9, 0.5]]))


@pytest.mark.parametrize("rule", RULES)
def test_copy_probability_is_valid_and_simplex_preserved(rule):
    population = build_population(_config(rule))
    for t in range(40):
        rewards = population.step(t)
        assert rewards.min().item() >= 0.0 and rewards.max().item() <= 1.0
    policies = population.policies
    assert policies.min().item() >= -1e-6
    assert (policies.sum(-1) - 1).abs().max().item() < 1e-4


def test_rules_consume_random_streams_identically():
    """Same seed => same first-step draws and same stream positions (CRN)."""
    populations = {r: build_population(_config(r)) for r in RULES}
    first = {r: p.step(0) for r, p in populations.items()}
    for rule in RULES[1:]:
        assert torch.equal(first["success"], first[rule])
    for t in range(1, 7):
        for p in populations.values():
            p.step(t)
    for name in ("arm", "reward", "partner", "copy"):
        draws = [p.streams.uniform(name, (6, 10)) for p in populations.values()]
        assert torch.equal(draws[0], draws[1]) and torch.equal(draws[0], draws[2])
