"""Gate for E0: compare re-implementation results with the Step-2 reference.

A numeric reference passes when |z| <= 2 with
z = (new - ref) / sqrt(se_new^2 + se_ref^2); bound references pass when the
bound holds. Exit status is non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

from hivemind.config import Config
from hivemind.experiments import load_experiment
from hivemind.io import ResultStore

ROOT = Path(__file__).resolve().parents[1]
Z_LIMIT = 2.0


def _stats(store: ResultStore, exp_id: str, name: str, config: Config, metric: str):
    """Return (mean, standard error over runs) of ``metric`` for one case."""
    directory = store.run_dir(exp_id, name, config)
    if not store.is_done(directory):
        raise SystemExit(f"missing result for '{name}'; run scripts/run.py first")
    values = np.load(directory / "per_run.npz")[metric].astype(np.float64)
    return values.mean(), values.std(ddof=1) / math.sqrt(len(values))


def evaluate(check: dict, mean: float, se: float) -> tuple[bool, str]:
    """Judge one check; return (passed, description)."""
    kind, ref = check["kind"], check.get("value")
    if kind == "proportion":
        se_ref = math.sqrt(ref * (1 - ref) / check["n"])
    elif kind == "samples":
        sample = np.asarray(check["values"], dtype=float)
        ref, se_ref = sample.mean(), sample.std(ddof=1) / math.sqrt(len(sample))
    elif kind == "upper_bound":
        return mean <= ref, f"<= {ref}"
    elif kind == "lower_bound":
        return mean >= ref, f">= {ref}"
    elif kind == "exact":
        return abs(mean - ref) <= check["tol"], f"== {ref} +- {check['tol']}"
    else:
        raise ValueError(f"unknown check kind '{kind}'")
    z = (mean - ref) / math.sqrt(se**2 + se_ref**2)
    return abs(z) <= Z_LIMIT, f"ref {ref:.4g} (se {se_ref:.3g}), z={z:+.2f}"


def main() -> None:
    """Run all checks of an experiment file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiment",
        type=Path,
        nargs="?",
        default=ROOT / "configs/experiments/e0_reproduce.yaml",
    )
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    experiment = load_experiment(args.experiment)
    configs = {item.name: item.config for item in experiment.runs}
    store = ResultStore(args.results)
    failures = 0
    for check in experiment.reference["checks"]:
        config = configs[check["case"]]
        mean, se = _stats(
            store, experiment.exp_id, check["case"], config, check["metric"]
        )
        passed, text = evaluate(check, mean, se)
        failures += not passed
        flag = "PASS" if passed else "FAIL"
        print(
            f"{flag}  {check['case']:<22} {check['metric']:<12} "
            f"new {mean:.4g} (se {se:.3g})  vs {text}"
        )
    print(
        f"\n{len(experiment.reference['checks']) - failures} passed, {failures} failed"
    )
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
