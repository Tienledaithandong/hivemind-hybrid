"""A batch of independent populations of tabular-policy agents.

State is a tensor ``(R, N, A)``: R independent runs, N agents, A arms. One
call to :meth:`Population.step` performs, for every agent simultaneously,

    pi_i += RL change from its own reward
          + beta_t * 1[u_i < p_copy] * (pi_partner - pi_i)

Both changes use the policies from *before* the step, as in the baseline.
An optional :class:`Constraint` (e.g. a probability floor) is applied last.
"""

from __future__ import annotations

import torch

from hivemind.constraints import Constraint, NoConstraint
from hivemind.coupling.base import CouplingRule, PartnerSampler, Schedule
from hivemind.envs.base import Bandit
from hivemind.learners.base import RLRule
from hivemind.rng import RandomStreams


class Population:
    """Vectorised population dynamics; depends only on the abstractions."""

    def __init__(
        self,
        runs: int,
        size: int,
        env: Bandit,
        rl_rule: RLRule,
        alpha: float,
        coupling: CouplingRule,
        beta: Schedule,
        partners: PartnerSampler,
        streams: RandomStreams,
        device: str | torch.device = "cpu",
        constraint: Constraint | None = None,
    ) -> None:
        """Start every agent from the uniform policy."""
        if rl_rule.max_step(alpha) + beta.maximum() > 1.0 + 1e-12:
            raise ValueError("alpha + beta must be <= 1")
        self.constraint = constraint or NoConstraint()
        self.runs, self.size = runs, size
        self.env, self.rl_rule, self.alpha = env, rl_rule, alpha
        self.coupling, self.beta, self.partners = coupling, beta, partners
        self.streams = streams
        self.policies = torch.full(
            (runs, size, env.n_actions),
            1.0 / env.n_actions,
            dtype=torch.float32,
            device=device,
        )

    def sample_arms(self) -> torch.Tensor:
        """Sample one arm per agent by inverse-CDF on a dedicated stream."""
        uniforms = self.streams.uniform("arm", (self.runs, self.size))
        cdf = self.policies.cumsum(dim=-1)
        arms = (uniforms.unsqueeze(-1) > cdf).sum(dim=-1)
        return arms.clamp_(max=self.env.n_actions - 1)

    def step(self, t: int) -> torch.Tensor:
        """Advance every agent one step and return the ``(R, N)`` rewards.

        All random streams are drawn on every step even when unused, so that
        streams stay aligned across rules (common random numbers).
        """
        shape = (self.runs, self.size)
        arms = self.sample_arms()
        rewards = self.env.pull(arms, self.streams.uniform("reward", shape))
        partners = self.partners.sample(self.streams.uniform("partner", shape))
        coins = self.streams.uniform("copy", shape)

        rl_change = self.rl_rule.delta(self.policies, arms, rewards, self.alpha)

        copy = coins < self.coupling.copy_probability(rewards, partners)
        index = partners.unsqueeze(-1).expand_as(self.policies)
        partner_policies = self.policies.gather(1, index)
        coupling_change = (
            self.beta(t)
            * copy.unsqueeze(-1).to(self.policies.dtype)
            * (partner_policies - self.policies)
        )

        self.policies = self.constraint.apply(
            self.policies + rl_change + coupling_change
        )
        self.coupling.observe(rewards)
        return rewards
