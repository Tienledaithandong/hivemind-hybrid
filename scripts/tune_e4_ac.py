"""Tune the E4 research ideas Ac1 and Ac2 on TUNING seeds (>= 10000) only.

Runs the grids of docs/04e1 section 5 per cell (alpha, beta, environment),
applies the pre-registered selection rule of ``tune_e4.select_best`` on the
seed-averaged results, and writes ``selected.json`` plus the evaluation
config ``configs/experiments/e4_ac_eval.yaml``.

Examples:
    python scripts/tune_e4_ac.py run            # resumable, one JSON per cell
    python scripts/tune_e4_ac.py select         # selected.json + eval YAML

"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from tune_e4 import (
    GRIDS,
    MAX_LOCK_INCREASE,
    build_candidates,
    check_tuning_seeds,
    select_best,
)

ROOT = Path(__file__).resolve().parents[1]
TUNING_DIR = ROOT / "results" / "e4_ac_tuning"
EVAL_YAML = ROOT / "configs" / "experiments" / "e4_ac_eval.yaml"
IDEAS = ("ac1", "ac2")
ENVS = ("near zero", "evenly spaced", "near one")
MAIN_CELLS = [(a, b) for a in (0.05, 0.1) for b in (0.05, 0.2)]
# Exploratory small-beta regime (docs/04e3): alpha 0.1, evenly spaced only.
SMALL_BETA_CELLS = [(0.1, 0.002), (0.1, 0.01)]
TUNING_SEEDS = (10_000, 10_001)
METRICS = ("f_lock", "t90", "regret_auc")
CONTROL_P = 0.5


def cell_list() -> list[tuple[str, float, float]]:
    """Return ``(preset, alpha, beta)`` for every tuned cell."""
    cells = [(env, a, b) for env in ENVS for a, b in MAIN_CELLS]
    cells += [("evenly spaced", a, b) for a, b in SMALL_BETA_CELLS]
    return cells


def cell_key(preset: str, alpha: float, beta: float) -> str:
    """Return a file-name-safe key of a cell."""
    return f"{preset.replace(' ', '_')}_a{alpha:g}_b{beta:g}"


def baseline_candidates(preset, alpha, beta, seeds, runs, size):
    """Return the baseline (CL + success) configs on the tuning seeds."""
    from hivemind.config import Config

    out = []
    for seed in check_tuning_seeds(seeds):
        data = {
            "env": {"preset": preset},
            "population": {"runs": runs, "size": size},
            "rl": {"alpha": alpha},
            "coupling": {"name": "success", "beta": beta},
            "train": {"steps": None, "horizon_c": 150.0},
            "seed": seed,
        }
        out.append((f"baseline_s{seed}", Config.from_dict(data)))
    return out


def run_cell(preset, alpha, beta, seeds, runs, size) -> dict[str, Any]:
    """Run baseline and both grids of one cell; average over seeds."""
    from hivemind.runner import run_config

    jobs = baseline_candidates(preset, alpha, beta, seeds, runs, size)
    for idea in IDEAS:
        jobs += build_candidates(idea, alpha, beta, preset, seeds, runs, size)
    by_point: dict[str, list[dict[str, float]]] = defaultdict(list)
    skipped: list[str] = []
    for name, config in jobs:
        point = name.rsplit("_s", 1)[0]
        try:
            summary = run_config(config).summary
        except ValueError as error:  # e.g. alpha * cap + beta > 1
            skipped.append(f"{point}: {error}")
            continue
        by_point[point].append({m: float(summary[m]) for m in METRICS})
        print(name, by_point[point][-1], flush=True)
    points = {
        p: {m: sum(r[m] for r in rows) / len(rows) for m in METRICS}
        | {"n_seeds": len(rows)}
        for p, rows in by_point.items()
    }
    return {
        "preset": preset,
        "alpha": alpha,
        "beta": beta,
        "seeds": list(seeds),
        "runs": runs,
        "points": points,
        "skipped": sorted(set(skipped)),
    }


def command_run(args: argparse.Namespace) -> None:
    """Run (resumably) every cell of the tuning plan."""
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    for preset, alpha, beta in cell_list():
        path = TUNING_DIR / f"cell_{cell_key(preset, alpha, beta)}.json"
        if path.exists():
            print("skip", path.name)
            continue
        print("cell", preset, alpha, beta, flush=True)
        result = run_cell(preset, alpha, beta, args.seeds, args.runs, args.size)
        path.write_text(json.dumps(result, indent=2))


def point_values(idea: str, point: str) -> dict[str, float]:
    """Return ``{dotted key: value}`` of ``point`` (robust to ``eta_b``)."""
    rest = point[len(idea) + 1 :]
    keys = [k.split(".")[-1] for k in GRIDS[idea]]
    out: dict[str, float] = {}
    for i, leaf in enumerate(keys):
        start = rest.index(leaf)
        end = len(rest)
        if i + 1 < len(keys):
            end = rest.index("_" + keys[i + 1], start)
        out[list(GRIDS[idea])[i]] = float(rest[start + len(leaf) : end])
    return out


def command_select(args: argparse.Namespace) -> None:
    """Apply the selection rule per cell and write selected.json + eval YAML."""
    selected: dict[str, Any] = {}
    for preset, alpha, beta in cell_list():
        path = TUNING_DIR / f"cell_{cell_key(preset, alpha, beta)}.json"
        cell = json.loads(path.read_text())
        points = cell["points"]
        base = points["baseline"]
        entry: dict[str, Any] = {
            "preset": preset,
            "alpha": alpha,
            "beta": beta,
            "baseline": base,
        }
        for idea in IDEAS:
            pool = {p: v for p, v in points.items() if p.startswith(idea + "_")}
            best = select_best(pool, base["f_lock"])
            ok = pool[best]["f_lock"] <= base["f_lock"] + MAX_LOCK_INCREASE
            entry[idea] = {
                "point": best,
                "params": {
                    k.split(".")[-1]: v for k, v in point_values(idea, best).items()
                },
                "metrics": pool[best],
                "non_inferior": bool(ok),
                "n_points": len(pool),
            }
        selected[cell_key(preset, alpha, beta)] = entry
    (TUNING_DIR / "selected.json").write_text(json.dumps(selected, indent=2))
    write_eval_yaml(selected)
    print("wrote selected.json and", EVAL_YAML)


def write_eval_yaml(selected: dict[str, Any]) -> None:
    """Write the evaluation experiment (seed 0, R=200, N=200)."""
    cases = []
    for key, entry in selected.items():
        preset, alpha, beta = entry["preset"], entry["alpha"], entry["beta"]
        small = (alpha, beta) in SMALL_BETA_CELLS
        tag = f"{'x_' if small else ''}{key}"
        common = {"env.preset": preset, "rl.alpha": alpha, "coupling.beta": beta}
        ac1 = entry["ac1"]["params"]
        ac2 = entry["ac2"]["params"]
        cases.append(
            {
                "name": f"ac1_{tag}",
                "set": {
                    **common,
                    "coupling.name": "fermi_ema",
                    "coupling.params": ac1,
                },
            }
        )
        cases.append(
            {
                "name": f"ratematched_{tag}",
                "set": {
                    **common,
                    "coupling.name": "constant_rate",
                    "coupling.params": {"p": CONTROL_P},
                },
            }
        )
        cases.append(
            {
                "name": f"ac2_{tag}",
                "set": {**common, "rl.name": "mcl", "rl.params": ac2},
            }
        )
        if small:  # no e3 cell exists for beta = 0.002 / 0.01 at the same hash
            cases.append({"name": f"baseline_{tag}", "set": common})
    spec = {
        "exp_id": "e4_ac",
        "description": (
            "E4 research ideas Ac1 (Fermi-EMA imitation) and Ac2 (Maynard-CL) "
            "on EVALUATION seed 0 (R=200, N=200), hyper-parameters tuned per "
            "cell on seeds >= 10000 (results/e4_ac_tuning/selected.json). "
            "Rate-matched control for Ac1: coupling constant_rate p=0.5. "
            "Baseline and neutral_matched cells of the main grid are read from "
            "results/e3_success_signal (same config hash). Cells prefixed x_ "
            "are the exploratory small-beta set (outside the plan)."
        ),
        "base": {
            "env": {
                "name": "linear",
                "preset": "evenly spaced",
                "n_action": 10,
                "gap": 0.1,
            },
            "population": {"runs": 200, "size": 200},
            "rl": {"name": "cl", "alpha": 0.1},
            "coupling": {"name": "success", "beta": 0.05, "partners": "complete"},
            "train": {"steps": None, "horizon_c": 150, "log_every": 100},
            "seed": 0,
        },
        "cases": cases,
    }
    EVAL_YAML.write_text(yaml.safe_dump(spec, sort_keys=False, width=88))


def main(argv: list[str] | None = None) -> None:
    """Dispatch the sub-command."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--seeds", type=int, nargs="+", default=list(TUNING_SEEDS))
    run.add_argument("--runs", type=int, default=50)
    run.add_argument("--size", type=int, default=200)
    sub.add_parser("select")
    args = parser.parse_args(argv)
    if args.command == "run":
        check_tuning_seeds(args.seeds)
        command_run(args)
    else:
        command_select(args)


if __name__ == "__main__":
    main()
