"""Analyse E1 (H1): lock-in of pure Cross Learning vs alpha and noise.

Reads ``results/e1_lockin/*/`` and writes ``results/e1_lockin/analysis.json``
and ``analysis.md``. Decision rule (pre-registered in the YAML):
H1 is rejected if the 95% CI of the alpha coefficient contains 0, or if
F_lock is not monotone in alpha within every gap level.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from hivemind.stats import bootstrap_ci


def clopper_pearson_upper(k: int, n: int, level: float = 0.95) -> float:
    """One-sided upper bound for a binomial proportion (bisection)."""
    if k >= n:
        return 1.0
    target = 1.0 - level
    low, high = k / n, 1.0
    for _ in range(60):
        mid = (low + high) / 2
        # P(X <= k | p = mid) via log-pmf sum
        log_p = [
            _log_comb(n, i) + i * np.log(mid) + (n - i) * np.log1p(-mid)
            for i in range(k + 1)
        ]
        cdf = float(np.exp(log_p).sum())
        low, high = (mid, high) if cdf > target else (low, mid)
    return high


def _log_comb(n: int, k: int) -> float:
    from math import lgamma

    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)


def load_cells(root: Path) -> list[dict]:
    """Load every finished cell below ``root``."""
    cells = []
    for directory in sorted(root.glob("*__*")):
        if not (directory / "metrics.json").exists():
            continue
        with open(directory / "config.yaml", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        per_run = np.load(directory / "per_run.npz")
        cells.append(
            {
                "name": directory.name.split("__")[0],
                "alpha": config["rl"]["alpha"],
                "gap": config["env"]["gap"],
                "f_lock": per_run["f_lock"].astype(np.float64),
                "size": config["population"]["size"],
            }
        )
    return cells


def fit_logit(cells: list[dict], n_boot: int, seed: int = 0) -> dict:
    """Fit logit(F_lock) ~ a + b*alpha + c*gap; bootstrap CI over runs.

    Cells are resampled over runs (independent populations), each cell
    separately, which respects the clustering of agents within a run.
    """
    alphas = np.array([c["alpha"] for c in cells])
    gaps = np.array([c["gap"] for c in cells])
    design = np.column_stack([np.ones(len(cells)), alphas, gaps])
    rng = np.random.default_rng(seed)

    def fit(means: np.ndarray) -> np.ndarray:
        clipped = np.clip(means, 0.5 / 200 / 200, 1 - 0.5 / 200 / 200)
        logit = np.log(clipped / (1 - clipped))
        return np.linalg.lstsq(design, logit, rcond=None)[0]

    point = fit(np.array([c["f_lock"].mean() for c in cells]))
    boots = np.empty((n_boot, 3))
    for b in range(n_boot):
        means = np.array(
            [
                c["f_lock"][rng.integers(0, len(c["f_lock"]), len(c["f_lock"]))].mean()
                for c in cells
            ]
        )
        boots[b] = fit(means)
    low, high = np.quantile(boots, [0.025, 0.975], axis=0)
    names = ["intercept", "alpha", "gap"]
    return {
        n: {"coef": float(point[i]), "ci_low": float(low[i]), "ci_high": float(high[i])}
        for i, n in enumerate(names)
    }


def monotone_in_alpha(cells: list[dict]) -> dict[float, bool]:
    """Return, for each gap, whether mean F_lock is non-decreasing in alpha."""
    result = {}
    for gap in sorted({c["gap"] for c in cells}):
        row = sorted((c for c in cells if c["gap"] == gap), key=lambda c: c["alpha"])
        means = [c["f_lock"].mean() for c in row]
        result[gap] = bool(all(b >= a for a, b in zip(means, means[1:])))
    return result


def main() -> None:
    """Run the analysis and write the report files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/e1_lockin"))
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    cells = load_cells(args.root)
    if len(cells) < 12:
        raise SystemExit(f"expected 12 finished cells, found {len(cells)}")

    rows = []
    for cell in sorted(cells, key=lambda c: (c["gap"], c["alpha"])):
        mean, low, high = bootstrap_ci(cell["f_lock"], n_boot=5000)
        n_agents = len(cell["f_lock"]) * cell["size"]
        k = int(round(mean * n_agents))
        rows.append(
            {
                "gap": cell["gap"],
                "alpha": cell["alpha"],
                "f_lock": mean,
                "ci_low": low,
                "ci_high": high,
                "cp_upper_95": clopper_pearson_upper(k, n_agents) if k < 5 else None,
            }
        )

    fit = fit_logit(cells, args.n_boot)
    mono = monotone_in_alpha(cells)
    rejected = (fit["alpha"]["ci_low"] <= 0 <= fit["alpha"]["ci_high"]) or not all(
        mono.values()
    )
    verdict = "H1 REJECTED" if rejected else "H1 SUPPORTED"

    out = {"cells": rows, "fit": fit, "monotone_in_alpha": mono, "verdict": verdict}
    (args.root / "analysis.json").write_text(json.dumps(out, indent=2))

    lines = ["| gap | alpha | F_lock | 95% CI | CP upper |", "|---|---|---|---|---|"]
    for r in rows:
        cp = "" if r["cp_upper_95"] is None else f"{r['cp_upper_95']:.4f}"
        lines.append(
            f"| {r['gap']} | {r['alpha']} | {r['f_lock']:.4f} | "
            f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}] | {cp} |"
        )
    lines += ["", "logit(F_lock) ~ a + b*alpha + c*gap:"]
    for name, v in fit.items():
        lines.append(
            f"- {name}: {v['coef']:+.3f} [{v['ci_low']:+.3f}, {v['ci_high']:+.3f}]"
        )
    lines += [f"- monotone in alpha per gap: {mono}", "", f"**{verdict}**"]
    text = "\n".join(lines)
    (args.root / "analysis.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
