"""Write the Hu1/Hu2 evaluation experiment files from the tuning results.

Reads ``results/e4_hu_tuning/*.json`` (tuning seeds >= 10000 only) and writes
``configs/experiments/e4_hu_{main,lowbeta,explore}.yaml``. Every file has
``exp_id: e4_hu`` and evaluates seed 0 (R = 200, N = 200). Baseline cells of
the main matrix are NOT written: they are cells of ``e3_success_signal`` with
the same hash and are reused by the analysis.

Run once, after tuning; the generated files are committed before evaluation.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE = {
    "env": {"name": "linear", "preset": "evenly spaced", "n_action": 10, "gap": 0.1},
    "population": {"runs": 200, "size": 200},
    "rl": {"name": "cl", "alpha": 0.1},
    "coupling": {"name": "success", "beta": 0.05, "partners": "complete"},
    "train": {"steps": None, "horizon_c": 150, "log_every": 100},
    "seed": 0,
}
FLOAT = r"([0-9.]+(?:e-?[0-9]+)?)"


def _fmt(value: float) -> str:
    return f"{value:g}"


def case_from_cell(cell: dict[str, Any]) -> dict[str, Any]:
    """Build the evaluation case of one tuned cell (chosen hyper-parameters)."""
    idea, alpha, preset = cell["idea"], cell["alpha"], cell["preset"]
    chosen = cell["chosen"]
    overrides: dict[str, Any] = {"env.preset": preset, "rl.alpha": alpha}
    if cell["horizon_c"] != 150.0:
        overrides["train.horizon_c"] = cell["horizon_c"]
    if cell["theta"] != 0.98:
        overrides["theta"] = cell["theta"]
    if idea == "hu1":
        tau = float(re.search(rf"tau_frac{FLOAT}_", chosen).group(1))
        beta0 = float(re.search(rf"beta{FLOAT}$", chosen).group(1))
        overrides.update(
            {
                "coupling.beta": beta0,
                "coupling.schedule": "exp_decay",
                "coupling.schedule_params": {"tau_frac": tau},
            }
        )
        name = f"{idea}_{preset}_alpha{_fmt(alpha)}"
    else:
        eps = float(re.search(rf"eps{FLOAT}$", chosen).group(1))
        overrides.update(
            {
                "coupling.beta": cell["beta"],
                "constraint": {"name": "prob_floor", "params": {"eps": eps}},
            }
        )
        name = f"{idea}_{preset}_alpha{_fmt(alpha)}_beta{_fmt(cell['beta'])}"
    if cell["horizon_c"] != 150.0:
        name += f"_h{_fmt(cell['horizon_c'])}"
    return {"name": name, "set": overrides}


def reused_from_e3(beta: float, horizon_c: float, theta: float) -> bool:
    """Return True if the baseline is a cell of ``e3_success_signal``."""
    return beta in (0.05, 0.2) and horizon_c == 150.0 and theta == 0.98


def baseline_case(
    preset: str, alpha: float, beta: float, horizon_c: float, theta: float
) -> dict[str, Any]:
    """Return a constant-beta ``success`` baseline cell."""
    overrides: dict[str, Any] = {
        "env.preset": preset,
        "rl.alpha": alpha,
        "coupling.beta": beta,
    }
    if horizon_c != 150.0:
        overrides["train.horizon_c"] = horizon_c
    if theta != 0.98:
        overrides["theta"] = theta
    name = f"base_{preset}_alpha{_fmt(alpha)}_beta{_fmt(beta)}"
    if horizon_c != 150.0:
        name += f"_h{_fmt(horizon_c)}"
    if theta != 0.98:
        name += f"_theta{_fmt(theta)}"
    return {"name": name, "set": overrides}


def build_file(
    tuning: dict[str, Any], with_baselines: bool, description: str
) -> dict[str, Any]:
    """Assemble one experiment spec from a tuning JSON."""
    cases: dict[str, dict[str, Any]] = {}
    for cell in tuning["cells"]:
        case = case_from_cell(cell)
        cases[case["name"]] = case
        if not with_baselines:
            continue
        if cell["idea"] == "hu1":
            best = float(re.search(rf"beta{FLOAT}$", cell["best_constant"]).group(1))
            # Constants of the comparison set are all written (hashes of the
            # E3 cells are identical; run.py only computes the missing ones).
            extra = cell.get("const_betas", []) if cell["horizon_c"] == 150 else []
            betas = sorted({best, *extra})
        else:
            betas = [cell["beta"]]
        for beta in betas:
            if reused_from_e3(beta, cell["horizon_c"], cell["theta"]):
                continue
            base = baseline_case(
                cell["preset"], cell["alpha"], beta, cell["horizon_c"], cell["theta"]
            )
            cases[base["name"]] = base
    return {
        "exp_id": "e4_hu",
        "description": description,
        "base": BASE,
        "cases": list(cases.values()),
    }


def main() -> None:
    """Generate the three evaluation experiment files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tuning", type=Path, default=ROOT / "results/e4_hu_tuning")
    parser.add_argument("--out", type=Path, default=ROOT / "configs/experiments")
    args = parser.parse_args()
    plan = {
        "e4_hu_main": (
            ["hu1.json", "hu2.json"],
            True,
            "Hu1 (exp-decay beta) and Hu2 (eps floor) on the pre-registered "
            "matrix, hyper-parameters tuned on seeds >= 10000 (docs/04e2). "
            "Baselines are the identical cells of e3_success_signal.",
        ),
        "e4_hu_lowbeta": (
            ["hu1_lowbeta.json", "hu2_lowbeta.json"],
            True,
            "EXPLORATORY, outside the plan: small-beta regime where F_lock has "
            "headroom (alpha=0.1, horizon_c=300). Includes its own baselines.",
        ),
        "e4_hu_explore": (
            ["hu2x.json", "hu2x_lowbeta.json", "hu2s_lowbeta.json"],
            True,
            "EXPLORATORY, outside the plan: Hu2 with eps=1e-2 and relaxed "
            "theta=0.9 (eps=1e-2 caps p_opt at 0.91 < 0.98; baselines use the "
            "same theta=0.9; alpha=0.1 only) and Hu2 with eps in {1e-5, 1e-6} in the "
            "small-beta set.",
        ),
    }
    for stem, (files, baselines, description) in plan.items():
        cases: list[dict[str, Any]] = []
        for file in files:
            path = args.tuning / file
            if path.exists():
                tuning = json.loads(path.read_text())
                if stem == "e4_hu_explore":  # budget: alpha = 0.1 only
                    tuning["cells"] = [c for c in tuning["cells"] if c["alpha"] == 0.1]
                spec = build_file(tuning, baselines, description)
                cases += spec["cases"]
        unique = {c["name"]: c for c in cases}
        if not unique:
            continue
        spec = {
            "exp_id": "e4_hu",
            "description": description,
            "base": BASE,
            "cases": list(unique.values()),
        }
        (args.out / f"{stem}.yaml").write_text(
            yaml.safe_dump(spec, sort_keys=False, width=88)
        )
        print(stem, len(unique), "cases")


if __name__ == "__main__":
    main()
