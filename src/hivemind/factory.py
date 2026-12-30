"""Build a :class:`Population` from a :class:`Config` via the registries."""

from __future__ import annotations

import hivemind  # noqa: F401  (registers the built-in components)
from hivemind.batch_population import BatchPopulation
from hivemind.config import Config
from hivemind.constraints import CONSTRAINTS
from hivemind.coupling.base import COUPLINGS, PARTNER_SAMPLERS, SCHEDULES
from hivemind.envs.base import ENVS, Bandit
from hivemind.learners.base import RL_RULES
from hivemind.population import Population
from hivemind.rng import RandomStreams


def build_env(config: Config) -> Bandit:
    """Create the bandit described by ``config.env``."""
    env = config.env
    return ENVS.get(env.name)(
        preset=env.preset,
        n_action=env.n_action,
        gap=env.gap,
        device=config.device,
    )


def build_population(config: Config) -> Population | BatchPopulation:
    """Create a ready-to-step population (all rules resolved by name)."""
    if config.population.kind == "batch":
        return BatchPopulation(
            runs=config.population.runs,
            size=config.population.size,
            env=build_env(config),
            alpha=config.rl.alpha,
            batch=config.population.batch,
            streams=RandomStreams(config.seed, config.device),
            device=config.device,
        )
    coupling = config.coupling
    return Population(
        runs=config.population.runs,
        size=config.population.size,
        env=build_env(config),
        rl_rule=RL_RULES.get(config.rl.name)(**config.rl.params),
        alpha=config.rl.alpha,
        coupling=COUPLINGS.get(coupling.name)(**coupling.params),
        beta=SCHEDULES.get(coupling.schedule)(
            coupling.beta,
            horizon=config.resolved_steps(),
            **coupling.schedule_params,
        ),
        partners=PARTNER_SAMPLERS.get(coupling.partners)(),
        streams=RandomStreams(config.seed, config.device),
        device=config.device,
        constraint=CONSTRAINTS.get(config.constraint.name)(**config.constraint.params),
    )
