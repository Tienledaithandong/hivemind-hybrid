import dataclasses

import numpy as np
import pytest
import torch

from hivemind.config import Config
from hivemind.coupling import CompletePartners, SuccessCoupling
from hivemind.envs import LinearBandit
from hivemind.factory import build_population
from hivemind.learners import CrossLearning
from hivemind.registry import Registry
from hivemind.rng import RandomStreams


def _config(**overrides) -> Config:
    data = {
        "population": {"runs": 6, "size": 10},
        "train": {"steps": 50, "horizon_c": None},
        "seed": 1,
    }
    for key, value in overrides.items():
        section, name = key.split("__")
        data.setdefault(section, {})[name] = value
    return Config.from_dict(data)


def test_streams_are_reproducible_and_independent():
    a, b = RandomStreams(5), RandomStreams(5)
    assert torch.equal(a.uniform("x", (4, 4)), b.uniform("x", (4, 4)))
    assert not torch.equal(
        RandomStreams(5).uniform("x", (4, 4)), RandomStreams(5).uniform("y", (4, 4))
    )
    assert not torch.equal(
        RandomStreams(5).uniform("x", (4, 4)), RandomStreams(6).uniform("x", (4, 4))
    )


def test_bandit_rewards_stay_in_unit_interval_and_match_means():
    env = LinearBandit(preset="near one", n_action=10, gap=0.1)
    arms = torch.full((200_000,), 9)
    rewards = env.pull(arms, torch.rand(200_000))
    assert rewards.min() >= 0.0 and rewards.max() <= 1.0
    assert rewards.mean().item() == pytest.approx(0.9, abs=2e-3)
    assert env.optimal_action == 9


def test_bandit_rejects_gap_that_leaves_unit_interval():
    with pytest.raises(ValueError):
        LinearBandit(preset="near zero", gap=0.2)


def test_complete_partners_never_pick_self_and_cover_everyone():
    partners = CompletePartners().sample(torch.rand(50, 7))
    own = torch.arange(7).unsqueeze(0)
    assert (partners != own).all()
    assert set(partners.unique().tolist()) == set(range(7))


def test_policies_stay_on_simplex_over_a_run():
    population = build_population(_config(coupling__beta=0.5, rl__alpha=0.3))
    for t in range(200):
        population.step(t)
    policies = population.policies
    assert policies.min().item() >= -1e-6
    assert (policies.sum(-1) - 1).abs().max().item() < 1e-4


def test_same_seed_is_bit_identical_and_different_seed_differs():
    def final(seed):
        population = build_population(dataclasses.replace(_config(), seed=seed))
        for t in range(30):
            population.step(t)
        return population.policies

    assert torch.equal(final(1), final(1))
    assert not torch.equal(final(1), final(2))


def test_pure_imitation_from_uniform_start_is_a_no_op():
    population = build_population(_config(rl__alpha=0.0, coupling__beta=0.5))
    for t in range(100):
        population.step(t)
    assert torch.allclose(
        population.policies, torch.full_like(population.policies, 0.1)
    )


def test_alpha_plus_beta_above_one_is_rejected():
    with pytest.raises(ValueError):
        _config(rl__alpha=0.6, coupling__beta=0.6)


def test_unknown_config_key_is_rejected():
    with pytest.raises(ValueError):
        Config.from_dict({"rl": {"alpha": 0.1, "typo": 1}})


def test_config_hash_ignores_device_but_not_seed():
    base = _config()
    assert base.hash() == dataclasses.replace(base, device="cuda").hash()
    assert base.hash() != dataclasses.replace(base, seed=99).hash()


def test_step_matches_loop_reference_implementation():
    """One vectorised step equals a plain per-agent loop given the same draws."""
    config = _config(rl__alpha=0.2, coupling__beta=0.4)
    population = build_population(config)
    # start from non-trivial policies so the check is meaningful
    gen = torch.Generator().manual_seed(0)
    population.policies = torch.softmax(torch.randn(6, 10, 10, generator=gen), -1)
    before = population.policies.clone()

    clone_streams = RandomStreams(config.seed)
    shape = (6, 10)
    u_arm = clone_streams.uniform("arm", shape)
    u_rew = clone_streams.uniform("reward", shape)
    u_par = clone_streams.uniform("partner", shape)
    coins = clone_streams.uniform("copy", shape)
    env = population.env

    population.step(0)

    expected = before.clone()
    arms = np.zeros(shape, dtype=int)
    for r in range(6):
        for i in range(10):
            arms[r, i] = int(
                np.searchsorted(
                    np.cumsum(before[r, i].numpy().astype(np.float64)),
                    float(u_arm[r, i]),
                    side="left",
                )
            )
    arms_t = torch.as_tensor(arms)
    rewards = env.pull(arms_t, u_rew)
    partners = CompletePartners().sample(u_par)
    for r in range(6):
        for i in range(10):
            onehot = torch.zeros(10)
            onehot[arms[r, i]] = 1
            change = 0.2 * rewards[r, i] * (onehot - before[r, i])
            j = int(partners[r, i])
            if coins[r, i] < rewards[r, j]:
                change = change + 0.4 * (before[r, j] - before[r, i])
            expected[r, i] = before[r, i] + change
    assert torch.allclose(population.policies, expected, atol=1e-5)


def test_cross_learning_delta_rows_sum_to_zero():
    policies = torch.softmax(torch.randn(3, 4, 5), -1)
    arms = torch.randint(0, 5, (3, 4))
    delta = CrossLearning().delta(policies, arms, torch.rand(3, 4), 0.3)
    assert delta.sum(-1).abs().max() < 1e-6


def test_success_coupling_returns_partner_reward():
    rewards = torch.tensor([[0.1, 0.5, 0.9]])
    partners = torch.tensor([[2, 0, 1]])
    out = SuccessCoupling().copy_probability(rewards, partners)
    assert torch.equal(out, torch.tensor([[0.9, 0.1, 0.5]]))


def test_registry_rejects_duplicates_and_lists_names():
    registry: Registry = Registry("thing")
    registry.register("a")(object)
    with pytest.raises(ValueError):
        registry.register("a")(object)
    with pytest.raises(KeyError, match="registered: a"):
        registry.get("b")
