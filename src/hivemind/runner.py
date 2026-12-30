"""Run one configuration: simulate, log curves, compute per-run metrics."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from hivemind import metrics
from hivemind.config import Config
from hivemind.factory import build_population
from hivemind.stats import bootstrap_ci
from hivemind.tracking import ExperimentLogger, NullLogger


@dataclass
class RunResult:
    """Everything produced by one configuration."""

    per_run: dict[str, np.ndarray]
    curves: dict[str, np.ndarray]
    summary: dict[str, float]
    wall_seconds: float


def _logged_scalars(population, shares, p_opt, reward_mean) -> dict[str, float]:
    """Run-averaged scalars written to TensorBoard."""
    policies = population.policies
    return {
        "p_opt/mean": p_opt.mean().item(),
        "p_opt/std_over_runs": p_opt.std().item(),
        "share/ok": shares.ok.mean().item(),
        "share/lock": shares.lock.mean().item(),
        "share/undecided": shares.undecided.mean().item(),
        "reward/mean": reward_mean.mean().item(),
        "policy/entropy": metrics.policy_entropy(policies).mean().item(),
        "policy/spread": metrics.policy_spread(policies).mean().item(),
    }


def _summarise(per_run: dict[str, np.ndarray], steps: int) -> dict[str, float]:
    """Mean and 95% bootstrap CI over runs for each per-run metric."""
    summary: dict[str, float] = {}
    for name in ("f_lock", "f_ok", "f_undecided", "t90", "regret_auc"):
        mean, low, high = bootstrap_ci(per_run[name])
        summary[f"{name}"] = mean
        summary[f"{name}_ci_low"] = low
        summary[f"{name}_ci_high"] = high
    summary["t90_censored"] = float(per_run["t90_censored"].mean())
    summary["min_policy"] = float(per_run["min_policy"].min())
    summary["max_simplex_error"] = float(per_run["simplex_error"].max())
    summary["steps"] = float(steps)
    return summary


def run_config(config: Config, logger: ExperimentLogger | None = None) -> RunResult:
    """Simulate ``config`` and return per-run metrics and curves."""
    logger = logger or NullLogger()
    start = time.perf_counter()
    population = build_population(config)
    steps = config.resolved_steps()
    runs, optimal = config.population.runs, population.env.optimal_action
    device = population.policies.device

    p_opt_curve = torch.empty((runs, steps), device=device)
    reward_curve = torch.empty((runs, steps), device=device)
    logged_steps: list[int] = []
    logged: dict[str, list[np.ndarray]] = {"ok": [], "lock": [], "undecided": []}

    for t in range(steps):
        rewards = population.step(t)
        p_opt = metrics.optimal_probability(population.policies, optimal)
        p_opt_curve[:, t] = p_opt
        reward_curve[:, t] = rewards.mean(dim=1)

        if (t + 1) % config.train.log_every == 0 or t == steps - 1:
            shares = metrics.classify_agents(population.policies, optimal, config.theta)
            logger.log_scalars(
                t + 1,
                _logged_scalars(population, shares, p_opt, reward_curve[:, t]),
            )
            logged_steps.append(t + 1)
            for key in logged:
                logged[key].append(getattr(shares, key).cpu().numpy())

    final = metrics.classify_agents(population.policies, optimal, config.theta)
    t90, censored = metrics.first_crossing(p_opt_curve, 0.9)
    regret = metrics.regret_auc(reward_curve, population.env.optimal_value)
    per_run = {
        "f_lock": final.lock.cpu().numpy(),
        "f_ok": final.ok.cpu().numpy(),
        "f_undecided": final.undecided.cpu().numpy(),
        "t90": t90.cpu().numpy().astype(np.float64),
        "t90_censored": censored.cpu().numpy(),
        "regret_auc": regret.cpu().numpy(),
        "p_opt_final": p_opt_curve[:, -1].cpu().numpy(),
        "min_policy": population.policies.amin(dim=(1, 2)).cpu().numpy(),
        "simplex_error": (population.policies.sum(-1) - 1.0)
        .abs()
        .amax(dim=1)
        .cpu()
        .numpy(),
    }
    summary = _summarise(per_run, steps)

    stride = max(1, steps // 500)
    curves = {
        "step": np.arange(steps)[::stride] + 1,
        "p_opt": p_opt_curve[:, ::stride].cpu().numpy(),
        "reward": reward_curve[:, ::stride].cpu().numpy(),
        "logged_step": np.asarray(logged_steps),
        **{f"share_{k}": np.stack(v) for k, v in logged.items()},
    }
    logger.log_hparams(
        {
            "alpha": config.rl.alpha,
            "beta": config.coupling.beta,
            "size": config.population.size,
            "rl": config.rl.name,
            "coupling": config.coupling.name,
            "schedule": config.coupling.schedule,
            "constraint": config.constraint.name,
            "preset": config.env.preset,
        },
        {
            "hparam/f_lock": summary["f_lock"],
            "hparam/t90": summary["t90"],
            "hparam/regret_auc": summary["regret_auc"],
        },
    )
    logger.close()
    return RunResult(per_run, curves, summary, time.perf_counter() - start)
