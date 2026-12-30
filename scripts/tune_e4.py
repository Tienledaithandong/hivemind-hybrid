"""Hyper-parameter search for the E4 ideas on TUNING seeds only (>= 10000).

The evaluation seeds 0-199 must never be used here (docs/03, section 3):
every entry point calls :func:`check_tuning_seeds` and refuses smaller seeds.

Example (list the plan, run nothing):
    python scripts/tune_e4.py --idea ac1 --alpha 0.1 --beta 0.2 --dry-run
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from hivemind.config import Config

MIN_TUNING_SEED = 10_000
MAX_LOCK_INCREASE = 0.03  # non-inferiority margin on F_lock (docs/03, section 4)
ROOT = Path(__file__).resolve().parents[1]
RELAXED_THETA = 0.9  # exploratory Hu2 (eps = 1e-2) only; see docs/04e2
IDEA_THETA: dict[str, float] = {"hu2x": RELAXED_THETA}

# idea -> {dotted config key: candidate values}; cartesian product per idea.
GRIDS: dict[str, dict[str, list[Any]]] = {
    "hu1": {
        "coupling.schedule_params.tau_frac": [0.2, 0.5],
        "coupling.beta": [0.2, 0.4],
    },
    # Primary Hu2 grid (docs/04e2): eps = 1e-2 caps p_opt at 0.91 < theta, so it
    # is a separate EXPLORATORY idea ("hu2x") evaluated with theta = 0.9.
    "hu2": {"constraint.params.eps": [1e-4, 1e-3]},
    "hu2x": {"constraint.params.eps": [1e-2]},
    # EXPLORATORY, added after seeing that eps >= 1e-4 stalls t90 (docs/04e2).
    "hu2s": {"constraint.params.eps": [1e-5, 1e-6]},
    "ac1": {
        "coupling.params.eta": [0.02, 0.05, 0.1, 0.2],
        "coupling.params.s": [3.0, 10.0, 30.0],
    },
    "ac2": {
        "rl.params.eta_b": [0.003, 0.01, 0.03],
        "rl.params.cap": [3.0, 5.0, 8.0],
    },
}

# Fixed part of each idea's config (merged before the grid values).
IDEA_BASE: dict[str, dict[str, Any]] = {
    "hu1": {"coupling.schedule": "exp_decay"},
    "hu2": {"constraint.name": "prob_floor"},
    "hu2x": {"constraint.name": "prob_floor"},
    "hu2s": {"constraint.name": "prob_floor"},
    "ac1": {"coupling.name": "fermi_ema"},
    "ac2": {"rl.name": "mcl"},
}


def check_tuning_seeds(seeds: Iterable[int]) -> list[int]:
    """Return ``seeds`` as a list, raising if any is below ``MIN_TUNING_SEED``."""
    seeds = [int(seed) for seed in seeds]
    bad = [seed for seed in seeds if seed < MIN_TUNING_SEED]
    if bad:
        raise ValueError(
            f"tuning seeds must be >= {MIN_TUNING_SEED} (0-199 are evaluation "
            f"seeds); got {bad[:5]}"
        )
    return seeds


def _set_dotted(data: dict[str, Any], key: str, value: Any) -> None:
    *parents, leaf = key.split(".")
    node = data
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = value


def build_candidates(
    idea: str,
    alpha: float,
    beta: float,
    preset: str,
    seeds: Iterable[int],
    runs: int = 50,
    size: int = 200,
    horizon_c: float = 150.0,
    theta: float | None = None,
    grid: Mapping[str, list[Any]] | None = None,
) -> list[tuple[str, Config]]:
    """Expand the grid of ``idea`` x ``seeds`` into named configurations.

    ``grid`` replaces the default grid of the idea (exploratory use only).
    """
    seeds = check_tuning_seeds(seeds)
    grid = GRIDS[idea] if grid is None else grid
    keys = list(grid)
    out: list[tuple[str, Config]] = []
    for values in itertools.product(*grid.values()):
        point = dict(zip(keys, values))
        for seed in seeds:
            data: dict[str, Any] = {
                "env": {"preset": preset},
                "population": {"runs": runs, "size": size},
                "rl": {"alpha": alpha},
                "coupling": {"name": "success", "beta": beta},
                "train": {"steps": None, "horizon_c": horizon_c},
                "seed": seed,
                "theta": IDEA_THETA.get(idea, 0.98) if theta is None else theta,
            }
            for key, value in {**IDEA_BASE[idea], **point}.items():
                _set_dotted(data, key, value)
            tag = "_".join(f"{k.split('.')[-1]}{v:g}" for k, v in point.items())
            name = f"{idea}_{tag}"
            out.append((f"{name}_s{seed}", Config.from_dict(data)))
    return out


def select_best(
    results: Mapping[str, Mapping[str, float]], baseline_f_lock: float
) -> str:
    """Pick the config with lowest t90 whose F_lock <= baseline + 3 points.

    Falls back to the lowest F_lock when no config is non-inferior.
    """
    ok = {
        name: r
        for name, r in results.items()
        if r["f_lock"] <= baseline_f_lock + MAX_LOCK_INCREASE
    }
    if ok:
        return min(ok, key=lambda name: ok[name]["t90"])
    return min(results, key=lambda name: results[name]["f_lock"])


def baseline_candidates(
    betas: Iterable[float],
    alpha: float,
    preset: str,
    seeds: Iterable[int],
    runs: int,
    size: int,
    theta: float,
    horizon_c: float = 150.0,
) -> list[tuple[str, Config]]:
    """Constant-beta ``success`` baselines (the comparator of the tuning)."""
    seeds = check_tuning_seeds(seeds)
    out: list[tuple[str, Config]] = []
    for beta in betas:
        for seed in seeds:
            config = Config.from_dict(
                {
                    "env": {"preset": preset},
                    "population": {"runs": runs, "size": size},
                    "rl": {"alpha": alpha},
                    "coupling": {"name": "success", "beta": beta},
                    "train": {"steps": None, "horizon_c": horizon_c},
                    "seed": seed,
                    "theta": theta,
                }
            )
            out.append((f"const_beta{beta:g}_s{seed}", config))
    return out


def average_over_seeds(
    per_seed: Mapping[str, Mapping[str, float]],
) -> dict[str, dict[str, float]]:
    """Average ``{name_s<seed>: metrics}`` over the seed suffix."""
    groups: dict[str, list[Mapping[str, float]]] = {}
    for name, metrics in per_seed.items():
        groups.setdefault(name.rsplit("_s", 1)[0], []).append(metrics)
    return {
        name: {key: sum(m[key] for m in items) / len(items) for key in items[0]}
        for name, items in groups.items()
    }


def tune_cell(
    idea: str,
    alpha: float,
    beta: float,
    preset: str,
    seeds: Iterable[int],
    runs: int,
    size: int,
    const_betas: Iterable[float],
    run_fn: Callable[[Config], Mapping[str, float]],
    horizon_c: float = 150.0,
    grid: Mapping[str, list[Any]] | None = None,
) -> dict[str, Any]:
    """Tune one idea in one cell on the tuning seeds and apply the 4e rule.

    Hu1 is compared with the best *constant* beta of ``const_betas`` (same
    horizon, i.e. same compute budget); Hu2 with the constant-beta baseline of
    the cell. The baseline F_lock used by :func:`select_best` is that of the
    comparator.
    """
    seeds = check_tuning_seeds(seeds)
    theta = IDEA_THETA.get(idea, 0.98)
    betas = list(const_betas) if idea == "hu1" else [beta]
    keys = ("f_lock", "t90", "t90_censored", "regret_auc")

    def evaluate(items: list[tuple[str, Config]]) -> dict[str, dict[str, float]]:
        raw = {}
        for name, config in items:
            summary = run_fn(config)
            raw[name] = {k: float(summary[k]) for k in keys}
        return average_over_seeds(raw)

    baselines = evaluate(
        baseline_candidates(betas, alpha, preset, seeds, runs, size, theta, horizon_c)
    )
    best_constant = select_best(baselines, min(r["f_lock"] for r in baselines.values()))
    reference = baselines[best_constant]
    candidates = evaluate(
        build_candidates(
            idea,
            alpha,
            beta,
            preset,
            seeds,
            runs=runs,
            size=size,
            horizon_c=horizon_c,
            grid=grid,
        )
    )
    chosen = select_best(candidates, reference["f_lock"])
    return {
        "idea": idea,
        "alpha": alpha,
        "beta": None if idea == "hu1" else beta,
        "preset": preset,
        "seeds": list(seeds),
        "runs": runs,
        "size": size,
        "theta": theta,
        "horizon_c": horizon_c,
        "grid": dict(GRIDS[idea] if grid is None else grid),
        "baselines": baselines,
        "const_betas": betas,
        "best_constant": best_constant,
        "candidates": candidates,
        "chosen": chosen,
        "chosen_beats_reference": bool(
            candidates[chosen]["f_lock"] <= reference["f_lock"]
            and candidates[chosen]["t90"] < reference["t90"]
        ),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--idea", choices=sorted(GRIDS), required=True)
    parser.add_argument("--alpha", type=float, nargs="+", required=True)
    parser.add_argument("--beta", type=float, nargs="+", required=True)
    parser.add_argument(
        "--const-betas",
        type=float,
        nargs="+",
        default=[0.05, 0.2, 0.4],
        help="Hu1 only: constant betas defining 'best constant beta'",
    )
    parser.add_argument(
        "--preset", nargs="+", default=["evenly spaced"], help="environments"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[MIN_TUNING_SEED])
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--size", type=int, default=200)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "e4_hu_tuning")
    parser.add_argument("--horizon-c", type=float, default=150.0)
    parser.add_argument(
        "--grid",
        nargs="*",
        default=None,
        help="EXPLORATORY: replace the grid, e.g. coupling.beta=0.005,0.01",
    )
    parser.add_argument("--tag", default="", help="suffix of the output file")
    parser.add_argument("--dry-run", action="store_true", help="only list configs")
    return parser.parse_args(argv)


def parse_grid(items: list[str] | None) -> dict[str, list[Any]] | None:
    """Parse ``key=v1,v2`` items into a grid (``None`` keeps the default)."""
    if not items:
        return None
    grid: dict[str, list[Any]] = {}
    for item in items:
        key, values = item.split("=", 1)
        grid[key] = [float(v) for v in values.split(",")]
    return grid


def main(argv: list[str] | None = None) -> None:
    """List (and optionally run) the tuning grid of one idea over cells."""
    args = parse_args(argv)
    check_tuning_seeds(args.seeds)
    grid = parse_grid(args.grid)
    betas = [args.beta[0]] if args.idea == "hu1" else args.beta
    cells = [
        (alpha, beta, preset)
        for alpha in args.alpha
        for beta in betas
        for preset in args.preset
    ]
    if args.dry_run:
        for alpha, beta, preset in cells:
            for name, config in build_candidates(
                args.idea,
                alpha,
                beta,
                preset,
                args.seeds,
                args.runs,
                args.size,
                args.horizon_c,
                grid=grid,
            ):
                print(preset, alpha, name, config.hash()[:8], config.resolved_steps())
        return
    from dataclasses import replace

    from hivemind.io import collect_meta
    from hivemind.runner import run_config

    def run_fn(config: Config) -> Mapping[str, float]:
        return run_config(replace(config, device="cpu")).summary

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.idea}{args.tag}.json"
    output: dict[str, Any] = {
        "meta": collect_meta("cpu", 0.0),
        "cells": [],
    }
    for alpha, beta, preset in cells:
        cell = tune_cell(
            args.idea,
            alpha,
            beta,
            preset,
            args.seeds,
            args.runs,
            args.size,
            args.const_betas,
            run_fn,
            horizon_c=args.horizon_c,
            grid=grid,
        )
        output["cells"].append(cell)
        print(
            f"{args.idea} a={alpha} b={cell['beta']} {preset}: "
            f"chosen={cell['chosen']} const={cell['best_constant']}",
            flush=True,
        )
        path.write_text(json.dumps(output, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
