"""Analyse E2 (H2): imitation coupling as an effective batch B_eff.

Inputs: ``results/e2a_pcl_calibration`` (P-CL curve F_lock(B) per alpha) and
``results/e2b_coupled_grid`` (coupled alpha x beta cells). Outputs (into the
e2b directory): ``analysis.json``, ``analysis.md`` and ``figures/*.png``.

Method (pre-registered in docs/03_experiment_plan.md, section E2):

* B_eff of a cell is the B at which the calibration curve has the same F_lock,
  by linear interpolation in log2 B. The curve is first made non-increasing
  with pool-adjacent-violators (PAVA); raw violations are tested and reported.
* A cell outside the curve range is *not* extrapolated: it gets a bound
  (B_eff >= B_max when F_lock <= F(B_max), B_eff <= 1 when F_lock >= F(1)).
* CIs: two-level bootstrap. Level 1 resamples the runs of every calibration
  cell, level 2 the runs of the coupled cell; the curve is rebuilt and the cell
  is inverted again in each replicate (bounds are kept as bounds).
* Rejection rule of H2: (i) B_eff not monotone in beta, or (ii) curves against
  beta/alpha differ by more than 1 in log2 B_eff, or (iii) coupled F_lock
  significantly below P-CL with B = N.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

INF = float("inf")


def load_cells(root: Path, metric: str = "f_lock") -> list[dict]:
    """Load every finished cell below ``root`` (per-run F_lock and config)."""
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
                "alpha": float(config["rl"]["alpha"]),
                "beta": float(config["coupling"]["beta"]),
                "batch": int(config["population"].get("batch", 1)),
                "size": int(config["population"]["size"]),
                "f_lock": per_run[metric].astype(np.float64),
                "f_undec": per_run["f_undecided"].astype(np.float64),
            }
        )
    return cells


def pava_nonincreasing(values: np.ndarray) -> np.ndarray:
    """Least-squares non-increasing fit (pool adjacent violators)."""
    blocks: list[list[float]] = []  # [mean, weight]
    for value in values:
        blocks.append([float(value), 1.0])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            mean2, w2 = blocks.pop()
            mean1, w1 = blocks.pop()
            blocks.append([(mean1 * w1 + mean2 * w2) / (w1 + w2), w1 + w2])
    return np.concatenate([[m] * int(w) for m, w in blocks])


def invert(log_b: np.ndarray, curve: np.ndarray, value: float) -> tuple[float, str]:
    """Return ``(log2 B_eff, kind)`` for ``value`` on a non-increasing curve.

    ``kind`` is ``interp``, ``lower`` (B_eff >= returned B, the smallest B whose
    curve value is <= ``value``) or ``upper`` (B_eff <= returned B, the largest B
    whose curve value is >= ``value``). Flat segments return their log-B midpoint.
    """
    if value >= curve[0]:
        above = np.nonzero(curve >= value)[0]
        last = int(above.max()) if len(above) else 0
        return float(log_b[last]), "upper"
    if value <= curve[-1]:
        below = np.nonzero(curve <= value)[0]
        first = int(below.min()) if len(below) else len(curve) - 1
        return float(log_b[first]), "lower"
    for k in range(len(curve) - 1):
        if curve[k] >= value >= curve[k + 1]:
            if curve[k] == curve[k + 1]:
                return float((log_b[k] + log_b[k + 1]) / 2), "interp"
            frac = (curve[k] - value) / (curve[k] - curve[k + 1])
            return float(log_b[k] + frac * (log_b[k + 1] - log_b[k])), "interp"
    raise AssertionError("unreachable")


def interval(x: float, kind: str) -> tuple[float, float]:
    """Interval of log2 B_eff implied by an inversion result."""
    if kind == "interp":
        return x, x
    return (x, INF) if kind == "lower" else (-INF, x)


class Calibration:
    """P-CL curve of one alpha: per-run F_lock for each B."""

    def __init__(self, alpha: float, cells: list[dict]) -> None:
        """Collect and sort the cells of ``alpha`` by batch size."""
        self.alpha = alpha
        self.cells = sorted(cells, key=lambda c: c["batch"])
        self.batches = np.array([c["batch"] for c in self.cells])
        self.log_b = np.log2(self.batches)
        self.runs = [c["f_lock"] for c in self.cells]

    def means(self, rng: np.random.Generator | None = None) -> np.ndarray:
        """Mean F_lock per B, optionally on a bootstrap resample of runs."""
        if rng is None:
            return np.array([r.mean() for r in self.runs])
        return np.array([r[rng.integers(0, len(r), len(r))].mean() for r in self.runs])

    def at(self, batch: int, rng: np.random.Generator | None = None) -> float:
        """F_lock at an exact B (mean over runs, optionally resampled)."""
        run = self.runs[list(self.batches).index(batch)]
        if rng is not None:
            run = run[rng.integers(0, len(run), len(run))]
        return float(run.mean())


def calibration_monotonicity(cal: Calibration, rng, n_boot: int) -> list[dict]:
    """For adjacent B, estimate P(F(B_next) > F(B)) by bootstrap."""
    draws = np.array([cal.means(rng) for _ in range(n_boot)])
    raw = cal.means()
    rows = []
    for k in range(len(raw) - 1):
        rows.append(
            {
                "alpha": cal.alpha,
                "b_from": int(cal.batches[k]),
                "b_to": int(cal.batches[k + 1]),
                "f_from": float(raw[k]),
                "f_to": float(raw[k + 1]),
                "increase": bool(raw[k + 1] > raw[k]),
                "p_increase": float((draws[:, k + 1] > draws[:, k]).mean()),
            }
        )
    return rows


def beff_cell(cal: Calibration, cell: dict, rng, n_boot: int) -> dict:
    """Point estimate and two-level bootstrap of B_eff for one coupled cell."""
    point_curve = pava_nonincreasing(cal.means())
    value = float(cell["f_lock"].mean())
    x, kind = invert(cal.log_b, point_curve, value)
    boot, kinds = np.empty(n_boot), []
    for b in range(n_boot):
        curve = pava_nonincreasing(cal.means(rng))
        run = cell["f_lock"][rng.integers(0, len(cell["f_lock"]), len(cell["f_lock"]))]
        boot[b], kind_b = invert(cal.log_b, curve, float(run.mean()))
        kinds.append(kind_b)
    return {
        "x": x,
        "kind": kind,
        "interval": interval(x, kind),
        "boot": boot,
        "boot_kinds": np.array(kinds),
    }


def fmt_beff(x: float, kind: str) -> str:
    """Human-readable B_eff with bound signs."""
    value = 2**x
    return {
        "interp": f"{value:.3g}",
        "lower": f">={value:.0f}",
        "upper": f"<={value:.0f}",
    }[kind]


def fmt_ci(info: dict) -> str:
    """CI of B_eff from the bootstrap; clipped ends are shown as bounds."""
    low, high = np.quantile(info["boot"], [0.025, 0.975])
    kinds = info["boot_kinds"]
    lo_s = f"<={2**low:.0f}" if (kinds == "upper").mean() > 0.025 else f"{2**low:.3g}"
    hi_s = f">={2**high:.0f}" if (kinds == "lower").mean() > 0.025 else f"{2**high:.3g}"
    return f"[{lo_s}, {hi_s}]"


def predictions(results, cals, cells, rng, n_boot):
    """Evaluate predictions (i)-(iii); return a dict of tables and verdicts."""
    alphas = sorted(cals)
    # (i) monotone in beta, paired bootstrap on shared calibration resamples
    mono = []
    for alpha in alphas:
        row = sorted((c for c in cells if c["alpha"] == alpha), key=lambda c: c["beta"])
        for first, second in zip(row, row[1:]):
            a = results[(alpha, first["beta"])]["boot"]
            b = results[(alpha, second["beta"])]["boot"]
            p_down = float((b < a).mean())
            mono.append(
                {
                    "alpha": alpha,
                    "beta_from": first["beta"],
                    "beta_to": second["beta"],
                    "p_decrease": p_down,
                    "significant_decrease": bool(p_down > 0.975),
                }
            )
    # (ii) collapse in beta/alpha at exactly shared ratios
    by_ratio: dict[float, list[dict]] = {}
    for cell in cells:
        if cell["beta"] > 0:
            ratio = round(cell["beta"] / cell["alpha"], 6)
            by_ratio.setdefault(ratio, []).append(cell)
    collapse = []
    for ratio, group in sorted(by_ratio.items()):
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                ra, rb = (
                    results[(a["alpha"], a["beta"])],
                    results[(b["alpha"], b["beta"])],
                )
                (alo, ahi), (blo, bhi) = ra["interval"], rb["interval"]
                min_gap = max(0.0, alo - bhi, blo - ahi)
                max_gap = max(ahi - blo, bhi - alo)
                diff = rb["boot"] - ra["boot"]
                if min_gap > 1:
                    status = "violates"
                elif max_gap <= 1:
                    status = "consistent"
                else:
                    status = "uninformative"
                collapse.append(
                    {
                        "ratio": ratio,
                        "alpha_a": a["alpha"],
                        "beta_a": a["beta"],
                        "alpha_b": b["alpha"],
                        "beta_b": b["beta"],
                        "min_gap_log2": float(min_gap),
                        "max_gap_log2": float(max_gap) if max_gap < INF else None,
                        "boot_diff_ci": [
                            float(np.quantile(diff, 0.025)),
                            float(np.quantile(diff, 0.975)),
                        ],
                        "status": status,
                    }
                )
    # (iii) coupled F_lock vs P-CL at B = N
    versus = []
    n_tests = sum(1 for c in cells if c["beta"] > 0)
    for cell in cells:
        if cell["beta"] == 0:
            continue
        cal = cals[cell["alpha"]]
        b_n = cell["size"]
        if b_n not in cal.batches:
            continue
        diffs = np.array(
            [
                cell["f_lock"][
                    rng.integers(0, len(cell["f_lock"]), len(cell["f_lock"]))
                ].mean()
                - cal.at(b_n, rng)
                for _ in range(n_boot)
            ]
        )
        raw_lo, raw_hi = np.quantile(diffs, [0.025, 0.975])
        bonf_hi = np.quantile(diffs, 1 - 0.025 / n_tests)
        delta = float(cell["f_lock"].mean() - cal.at(b_n))
        versus.append(
            {
                "alpha": cell["alpha"],
                "beta": cell["beta"],
                "f_coupled": float(cell["f_lock"].mean()),
                "f_pcl_N": cal.at(b_n),
                "delta": delta,
                "ci": [float(raw_lo), float(raw_hi)],
                "significantly_lower": bool(raw_hi < 0),
                "significantly_lower_bonferroni": bool(bonf_hi < 0),
                "lower_by_more_than_0.01": bool(raw_hi < 0 and delta < -0.01),
            }
        )
    return mono, collapse, versus


def verdict(mono, collapse, versus, monotone_cal, metric="f_lock") -> dict:
    """Apply the pre-registered rejection rule."""
    rej_i = any(m["significant_decrease"] for m in mono)
    rej_ii = any(c["status"] == "violates" for c in collapse)
    rej_iii = any(v["significantly_lower"] for v in versus)
    informative = [c for c in collapse if c["status"] != "uninformative"]
    if metric != "f_lock":
        rej_iii = False
    return {
        "calibration_monotone": monotone_cal,
        "i_rejected": rej_i,
        "ii_rejected": rej_ii,
        "ii_informative_pairs": f"{len(informative)}/{len(collapse)}",
        "iii_rejected": rej_iii,
        "iii_rejected_bonferroni": any(
            v["significantly_lower_bonferroni"] for v in versus
        ),
        "iii_rejected_practical": any(v["lower_by_more_than_0.01"] for v in versus),
        "H2": "REJECTED" if (rej_i or rej_ii or rej_iii) else "NOT REJECTED",
        "power_note": (
            "no pair informative: (ii) could not be tested; NOT REJECTED means "
            "'not refuted', not 'supported'"
            if not informative
            else ""
        ),
        "iii_note": "not evaluated for this metric" if metric != "f_lock" else "",
    }


def make_figures(out_dir: Path, cals, cells, results) -> bool:
    """Write PNG figures if matplotlib is installed; return whether it was."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = {0.02: "#1f77b4", 0.05: "#2ca02c", 0.1: "#ff7f0e", 0.2: "#d62728"}

    fig, ax = plt.subplots(figsize=(6, 4))
    for alpha, cal in sorted(cals.items()):
        ax.plot(cal.batches, cal.means(), "o-", color=colors[alpha], label=f"a={alpha}")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("B (effective batch)")
    ax.set_ylabel("F_lock")
    ax.set_title("P-CL calibration curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "calibration.png", dpi=130)
    plt.close(fig)

    for tag, xfun, xlabel in (
        ("beff_vs_beta", lambda c: c["beta"], "beta"),
        ("beff_vs_beta_over_alpha", lambda c: c["beta"] / c["alpha"], "beta/alpha"),
    ):
        fig, ax = plt.subplots(figsize=(6, 4))
        for alpha in sorted(cals):
            row = sorted(
                (c for c in cells if c["alpha"] == alpha and c["beta"] > 0), key=xfun
            )
            xs = [xfun(c) for c in row]
            ys = [2 ** results[(alpha, c["beta"])]["x"] for c in row]
            kinds = [results[(alpha, c["beta"])]["kind"] for c in row]
            ax.plot(xs, ys, "-", color=colors[alpha], alpha=0.5)
            for x, y, k in zip(xs, ys, kinds):
                marker = {"interp": "o", "lower": "^", "upper": "v"}[k]
                ax.plot(x, y, marker, color=colors[alpha])
            ax.plot([], [], "o-", color=colors[alpha], label=f"a={alpha}")
        ax.set_xscale("log")
        ax.set_yscale("log", base=2)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("B_eff  (triangle up = lower bound)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"{tag}.png", dpi=130)
        plt.close(fig)
    return True


def render(report: dict, have_figs: bool) -> str:
    """Markdown report."""
    metric = report["metric"]
    note = "" if metric == "f_lock" else " [EXPLORATORY, out of plan]"
    lines = [
        f"# E2 analysis (H2: coupling as effective batch B_eff), metric {metric}{note}",
        "",
    ]
    lines += [f"## P-CL calibration curve ({metric}, mean over runs)", ""]
    cal = report["calibration"]
    batches = sorted({int(b) for a in cal.values() for b in a})
    lines += ["| B | " + " | ".join(f"a={a}" for a in cal) + " |"]
    lines += ["|---|" + "---|" * len(cal)]
    for b in batches:
        lines += [
            f"| {b} | "
            + " | ".join(f"{cal[a].get(str(b), float('nan')):.4g}" for a in cal)
            + " |"
        ]
    lines += ["", "Raw monotonicity (adjacent B, bootstrap P(increase)):", ""]
    bad = [m for m in report["calibration_monotonicity"] if m["increase"]]
    if not bad:
        lines += ["no raw increase between adjacent B."]
    for m in bad:
        lines += [
            f"- a={m['alpha']}: B {m['b_from']}->{m['b_to']} "
            f"{m['f_from']:.4f}->{m['f_to']:.4f}, P(increase)={m['p_increase']:.3f}"
        ]
    lines += ["", "## B_eff per coupled cell", ""]
    lines += [f"| alpha | beta | beta/alpha | {metric} | F_undec | B_eff | 95% CI |"]
    lines += ["|---|---|---|---|---|---|---|"]
    for r in report["cells"]:
        lines += [
            f"| {r['alpha']} | {r['beta']} | {r['ratio']:.3g} | {r['f_lock']:.4g} | "
            f"{r['f_undec']:.4f} | {r['beff']} | {r['ci']} |"
        ]
    lines += ["", "## (i) monotone in beta (significant decreases only)", ""]
    sig = [m for m in report["monotone"] if m["significant_decrease"]]
    lines += [
        (
            f"adjacent pairs tested: {len(report['monotone'])}; "
            f"significant decreases: {len(sig)}"
        )
    ]
    for m in sig:
        lines += [
            (
                f"- a={m['alpha']}: beta {m['beta_from']}->{m['beta_to']} "
                f"P={m['p_decrease']:.3f}"
            )
        ]
    lines += ["", "## (ii) collapse in beta/alpha", ""]
    lines += [
        "| beta/alpha | (a, beta) A | (a, beta) B | min gap log2 "
        "| max gap log2 | status |"
    ]
    lines += ["|---|---|---|---|---|---|"]
    for c in report["collapse"]:
        mg = "inf" if c["max_gap_log2"] is None else f"{c['max_gap_log2']:.2f}"
        lines += [
            f"| {c['ratio']:g} | ({c['alpha_a']}, {c['beta_a']}) | "
            f"({c['alpha_b']}, {c['beta_b']}) | {c['min_gap_log2']:.2f} | "
            f"{mg} | {c['status']} |"
        ]
    lines += ["", "## (iii) coupled F_lock vs P-CL at B = N", ""]
    lines += [
        "| alpha | beta | F coupled | F P-CL(N) | delta | 95% CI "
        "| sig. lower | Bonferroni |"
    ]
    lines += ["|---|---|---|---|---|---|---|---|"]
    for v in report["versus"]:
        lines += [
            f"| {v['alpha']} | {v['beta']} | {v['f_coupled']:.4f} | "
            f"{v['f_pcl_N']:.4f} | "
            f"{v['delta']:+.4f} | [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] | "
            f"{v['significantly_lower']} | {v['significantly_lower_bonferroni']} |"
        ]
    lines += ["", "## Verdict", ""]
    for key, value in report["verdict"].items():
        lines += [f"- {key}: {value}"]
    lines += [
        "",
        "Figures: "
        + ("figures/*.png" if have_figs else "matplotlib not installed, tables only"),
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Run the analysis and write ``analysis.{md,json}`` and figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--calibration", type=Path, default=Path("results/e2a_pcl_calibration")
    )
    parser.add_argument(
        "--coupled", type=Path, default=Path("results/e2b_coupled_grid")
    )
    parser.add_argument(
        "--metric",
        choices=["f_lock", "t90"],
        default="f_lock",
        help="f_lock = pre-registered analysis; t90 = exploratory (out of plan)",
    )
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    cal_cells, cells = (
        load_cells(args.calibration, args.metric),
        load_cells(args.coupled, args.metric),
    )
    if not cal_cells or not cells:
        raise SystemExit("need finished e2a and e2b cells")
    cals = {
        a: Calibration(a, [c for c in cal_cells if c["alpha"] == a])
        for a in sorted({c["alpha"] for c in cal_cells})
    }
    cells = [c for c in cells if c["alpha"] in cals]

    mono_cal = [
        row
        for cal in cals.values()
        for row in calibration_monotonicity(cal, rng, args.n_boot)
    ]
    monotone_cal = not any(m["p_increase"] > 0.975 for m in mono_cal)

    results = {
        (c["alpha"], c["beta"]): beff_cell(cals[c["alpha"]], c, rng, args.n_boot)
        for c in cells
    }
    mono, collapse, versus = predictions(results, cals, cells, rng, args.n_boot)
    suffix = "" if args.metric == "f_lock" else f"_{args.metric}"
    if args.metric != "f_lock":
        versus = []  # prediction (iii) is defined on F_lock only

    rows = []
    for c in sorted(cells, key=lambda c: (c["alpha"], c["beta"])):
        info = results[(c["alpha"], c["beta"])]
        rows.append(
            {
                "alpha": c["alpha"],
                "beta": c["beta"],
                "ratio": c["beta"] / c["alpha"],
                "f_lock": float(c["f_lock"].mean()),
                "f_undec": float(c["f_undec"].mean()),
                "beff": fmt_beff(info["x"], info["kind"]),
                "beff_log2": info["x"],
                "kind": info["kind"],
                "ci": fmt_ci(info),
                "boot_frac_lower": float((info["boot_kinds"] == "lower").mean()),
                "boot_frac_upper": float((info["boot_kinds"] == "upper").mean()),
            }
        )
    report = {
        "metric": args.metric,
        "calibration": {
            str(a): {str(int(b)): float(m) for b, m in zip(cal.batches, cal.means())}
            for a, cal in cals.items()
        },
        "calibration_monotonicity": mono_cal,
        "cells": rows,
        "monotone": mono,
        "collapse": collapse,
        "versus": versus,
        "verdict": verdict(mono, collapse, versus, monotone_cal, args.metric),
    }
    have_figs = make_figures(args.coupled / f"figures{suffix}", cals, cells, results)
    (args.coupled / f"analysis{suffix}.json").write_text(json.dumps(report, indent=2))
    text = render(report, have_figs)
    (args.coupled / f"analysis{suffix}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
