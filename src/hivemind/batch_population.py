"""P-CL: independent Cross-Learning agents with an effective batch of ``B``.

This is the calibration reference of E2. Every agent keeps a policy ``pi`` and,
at each step, draws ``B`` arms independently from its *current* policy, observes
``B`` independent rewards ``r_b`` and moves by the **mean of the B Cross-Learning
updates**, all computed from the same pre-step ``pi``::

    pi += alpha * (1/B) * sum_b r_b * (e_{a_b} - pi)
        = alpha * (S - rbar * pi),   S_a = (1/B) sum_b r_b 1[a_b = a],
                                     rbar = sum_a S_a = mean of the B rewards.

For B = 1 this is exactly plain Cross Learning. The expected change equals the
single-sample one for every B (so the mean-field drift is unchanged) while its
variance shrinks like 1/B: B plays the role of an effective batch size. The
update stays on the simplex because it is a convex combination of valid CL
updates (alpha * r_b <= 1). Agents never interact, so there is no coupling.
"""

from __future__ import annotations

import torch

from hivemind.envs.base import Bandit
from hivemind.rng import RandomStreams


class BatchPopulation:
    """``runs`` x ``size`` independent agents, each learning from B samples."""

    def __init__(
        self,
        runs: int,
        size: int,
        env: Bandit,
        alpha: float,
        batch: int,
        streams: RandomStreams,
        device: str | torch.device = "cpu",
    ) -> None:
        """Start every agent from the uniform policy."""
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if batch < 1:
            raise ValueError("batch must be >= 1")
        self.runs, self.size = runs, size
        self.env, self.alpha, self.batch = env, alpha, batch
        self.streams = streams
        self.policies = torch.full(
            (runs, size, env.n_actions),
            1.0 / env.n_actions,
            dtype=torch.float32,
            device=device,
        )

    def sample_arms(self) -> torch.Tensor:
        """Sample ``(R, N, B)`` arms by inverse-CDF from each agent's policy."""
        shape = (self.runs, self.size, self.batch)
        uniforms = self.streams.uniform("arm", shape)
        cdf = self.policies.cumsum(dim=-1).contiguous()
        arms = torch.searchsorted(cdf, uniforms, right=True)
        return arms.clamp_(max=self.env.n_actions - 1)

    def step(self, t: int) -> torch.Tensor:
        """Advance every agent one step; return its ``(R, N)`` mean reward."""
        arms = self.sample_arms()
        shape = (self.runs, self.size, self.batch)
        rewards = self.env.pull(arms, self.streams.uniform("reward", shape))
        weighted = torch.zeros_like(self.policies).scatter_add_(-1, arms, rewards)
        mean_reward = rewards.mean(dim=-1)
        weighted /= self.batch
        self.policies = self.policies + self.alpha * (
            weighted - mean_reward.unsqueeze(-1) * self.policies
        )
        return mean_reward
