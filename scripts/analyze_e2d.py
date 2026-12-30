"""Analyse E2d (EXPLORATORY, outside the plan): H2 in the small-beta regime.

E2 left H2 undecided because every coupled cell with beta >= 0.01 had
F_lock = 0, so B_eff was only bounded below. E2d probes beta in
{0.0005, ..., 0.005} where F_lock is still positive. It reuses the machinery of
``scripts/analyze_e2.py`` (PAVA-monotone P-CL curve, inversion in log2 B,
two-level bootstrap, predictions (i)-(iii)) and adds:

* the P-CL curve is the union of ``e2a_pcl_calibration`` and
  ``e2d_calibration_fine`` (extra B in {3, 5, 6, 10, 12});
* the beta = 0 and beta = 0.01 cells are read from ``e2b_coupled_grid``;
* a pre-registered verdict (see ``configs/experiments/e2d_small_beta.yaml``);
* exploratory fits (no verdict): ``ln(B_eff - 1) ~ ln(beta/alpha)`` and an
  interpolated collapse check across alpha;
* ``--sensitivity``: theta in {0.9, 0.95} and N in {50, 1000} at alpha = 0.1.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import yaml

_SPEC = importlib.util.spec_from_file_location(
    "analyze_e2", Path(__file__).with_name("analyze_e2.py")
)
e2 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(e2)

ALPHAS = (0.05, 0.1, 0.2)
OLD_BETAS = (0.0, 0.01)
MIN_PINNED, MIN_INFORMATIVE = 8, 4


def load(root: Path) -> list[dict]:
    """Load finished cells and attach ``theta`` read from each config."""
    cells = e2.load_cells(root)
    done = [d for d in sorted(root.glob("*__*")) if (d / "metrics.json").exists()]
    for cell, directory in zip(cells, done):
        with open(directory / "config.yaml", encoding="utf-8") as handle:
            cell["theta"] = float(yaml.safe_load(handle).get("theta", 0.98))
    return cells


def build_calibrations(cal_cells: list[dict]) -> dict[float, e2.Calibration]:
    """One calibration curve per alpha (duplicate B are an error)."""
    cals = {}
    for alpha in sorted({c["alpha"] for c in cal_cells}):
        group = [c for c in cal_cells if c["alpha"] == alpha]
        batches = [c["batch"] for c in group]
        if len(set(batches)) != len(batches):
            raise ValueError(f"duplicate B in calibration of alpha={alpha}")
        cals[alpha] = e2.Calibration(alpha, group)
    return cals


def pinned_cells(rows: list[dict]) -> list[dict]:
    """Cells whose B_eff is pinned (interpolated) and strictly above 1."""
    return [
        r
        for r in rows
        if r["beta"] > 0 and r["kind"] == "interp" and r["beff_log2"] > 1e-9
    ]


def design(points: list[dict], with_alpha: bool) -> np.ndarray:
    """Design matrix [1, ln(beta/alpha) (, ln alpha)] of ``points``."""
    cols = [np.ones(len(points)), [math.log(p["ratio"]) for p in points]]
    if with_alpha:
        cols.append([math.log(p["alpha"]) for p in points])
    return np.column_stack(cols)


def fit_loglog(rows: list[dict], results: dict, rng, n_boot: int) -> dict:
    """Exploratory: OLS of ln(B_eff - 1) on ln(beta/alpha) (and ln alpha).

    Theory 'B_eff - 1 ~ beta/alpha' predicts slope 1 and no alpha term. A cell
    enters a bootstrap replicate only if its replicate B_eff is pinned and > 1.
    """
    points = pinned_cells(rows)
    out = {"n_cells": len(points)}
    if len(points) < 3:
        return {**out, "note": "fewer than 3 pinned cells, no fit"}

    def fit(sel: list[dict], ys: np.ndarray, with_alpha: bool) -> np.ndarray:
        return np.linalg.lstsq(design(sel, with_alpha), ys, rcond=None)[0]

    point_y = np.array([math.log(2 ** p["beff_log2"] - 1.0) for p in points])
    coef1, coef2 = fit(points, point_y, False), fit(points, point_y, True)
    draws1, draws2 = [], []
    for b in range(n_boot):
        sel, ys = [], []
        for p in points:
            info = results[(p["alpha"], p["beta"])]
            if info["boot_kinds"][b] == "interp" and info["boot"][b] > 1e-9:
                sel.append(p)
                ys.append(math.log(2 ** info["boot"][b] - 1.0))
        if len(sel) >= 4 and len({s["alpha"] for s in sel}) >= 2:
            draws1.append(fit(sel, np.array(ys), False))
            draws2.append(fit(sel, np.array(ys), True))
    out.update(
        {
            "slope": float(coef1[1]),
            "intercept": float(coef1[0]),
            "n_boot_used": len(draws1),
        }
    )
    if draws1:
        d1, d2 = np.array(draws1), np.array(draws2)
        out["slope_ci"] = [float(v) for v in np.quantile(d1[:, 1], [0.025, 0.975])]
        out["slope_with_alpha"] = float(coef2[1])
        out["slope_with_alpha_ci"] = [
            float(v) for v in np.quantile(d2[:, 1], [0.025, 0.975])
        ]
        out["alpha_term"] = float(coef2[2])
        out["alpha_term_ci"] = [float(v) for v in np.quantile(d2[:, 2], [0.025, 0.975])]
    return out


def interpolated_collapse(rows: list[dict]) -> list[dict]:
    """Exploratory: gap in log2 B_eff between alphas at equal beta/alpha.

    For each pinned cell of alpha a, interpolate (linear in ln beta/alpha) the
    pinned cells of every other alpha b inside b's ratio range.
    """
    points = pinned_cells(rows)
    out = []
    for a in sorted({p["alpha"] for p in points}):
        for b in sorted({p["alpha"] for p in points}):
            if b <= a:
                continue
            ref = sorted(
                (p for p in points if p["alpha"] == b), key=lambda p: p["ratio"]
            )
            if len(ref) < 2:
                continue
            xs = np.log([p["ratio"] for p in ref])
            ys = np.array([p["beff_log2"] for p in ref])
            for p in (q for q in points if q["alpha"] == a):
                x = math.log(p["ratio"])
                if xs[0] <= x <= xs[-1]:
                    out.append(
                        {
                            "alpha_a": a,
                            "alpha_b": b,
                            "ratio": p["ratio"],
                            "gap_log2": float(
                                abs(p["beff_log2"] - np.interp(x, xs, ys))
                            ),
                        }
                    )
    return out


def beff_rows(cells: list[dict], results: dict) -> list[dict]:
    """Table rows (one per coupled cell)."""
    rows = []
    for c in sorted(cells, key=lambda c: (c["alpha"], c["beta"])):
        info = results[(c["alpha"], c["beta"])]
        rows.append(
            {
                "alpha": c["alpha"],
                "beta": c["beta"],
                "ratio": c["beta"] / c["alpha"],
                "new": c["beta"] not in OLD_BETAS,
                "f_lock": float(c["f_lock"].mean()),
                "f_undec": float(c["f_undec"].mean()),
                "beff": e2.fmt_beff(info["x"], info["kind"]),
                "beff_log2": info["x"],
                "kind": info["kind"],
                "ci": e2.fmt_ci(info),
            }
        )
    return rows


def decide(mono, collapse, versus, rows, cells) -> dict:
    """Apply the rule pre-registered in e2d_small_beta.yaml."""
    rej_i = any(m["significant_decrease"] for m in mono)
    rej_ii = any(c["status"] == "violates" for c in collapse)
    rej_iii = any(v["significantly_lower"] for v in versus)
    size = max(c["size"] for c in cells)
    above_n = [r for r in rows if r["kind"] == "interp" and 2 ** r["beff_log2"] > size]
    informative = [c for c in collapse if c["status"] != "uninformative"]
    consistent = [c for c in collapse if c["status"] == "consistent"]
    new = [r for r in rows if r["new"]]
    pinned = [r for r in new if r["kind"] == "interp"]
    rejected = rej_i or rej_ii or rej_iii or bool(above_n)
    supported = (
        not rejected
        and len(pinned) >= MIN_PINNED
        and len(informative) >= MIN_INFORMATIVE
        and len(consistent) == len(informative)
    )
    return {
        "i_rejected": rej_i,
        "ii_rejected": rej_ii,
        "iii_rejected": rej_iii,
        "beff_point_above_N": len(above_n),
        "new_cells_pinned": f"{len(pinned)}/{len(new)}",
        "ii_informative_pairs": f"{len(informative)}/{len(collapse)}",
        "ii_consistent_pairs": f"{len(consistent)}/{len(collapse)}",
        "H2": (
            "REJECTED"
            if rejected
            else "SUPPORTED"
            if supported
            else "NOT REJECTED (not supported)"
        ),
    }


def render(report: dict) -> str:
    """Markdown report of the main analysis."""
    lines = ["# E2d analysis (EXPLORATORY, out of plan): H2 at small beta", ""]
    lines += ["## B_eff per coupled cell", ""]
    lines += [
        "| alpha | beta | beta/alpha | F_lock | F_undec | B_eff | 95% CI | source |"
    ]
    lines += ["|---|---|---|---|---|---|---|---|"]
    for r in report["cells"]:
        src = "e2d" if r["new"] else "e2b"
        lines += [
            f"| {r['alpha']} | {r['beta']} | {r['ratio']:.3g} | {r['f_lock']:.4f} | "
            f"{r['f_undec']:.4f} | {r['beff']} | {r['ci']} | {src} |"
        ]
    lines += ["", "## (i) monotone in beta", ""]
    sig = [m for m in report["monotone"] if m["significant_decrease"]]
    lines += [f"pairs {len(report['monotone'])}; significant decreases {len(sig)}"]
    for m in report["monotone"]:
        lines += [
            f"- a={m['alpha']}: beta {m['beta_from']}->{m['beta_to']} "
            f"P(decrease)={m['p_decrease']:.3f}"
        ]
    lines += ["", "## (ii) collapse at exactly shared beta/alpha", ""]
    lines += [
        "| beta/alpha | A (alpha, beta) | B (alpha, beta) | min gap "
        "| max gap | status |"
    ]
    lines += ["|---|---|---|---|---|---|"]
    for c in report["collapse"]:
        mg = "inf" if c["max_gap_log2"] is None else f"{c['max_gap_log2']:.2f}"
        lines += [
            f"| {c['ratio']:g} | ({c['alpha_a']}, {c['beta_a']}) | "
            f"({c['alpha_b']}, {c['beta_b']}) | {c['min_gap_log2']:.2f} | {mg} | "
            f"{c['status']} |"
        ]
    lines += ["", "## (iii) coupled F_lock vs P-CL at B = N", ""]
    lines += ["| alpha | beta | F coupled | F P-CL(N) | delta | 95% CI | sig. lower |"]
    lines += ["|---|---|---|---|---|---|---|"]
    for v in report["versus"]:
        lines += [
            f"| {v['alpha']} | {v['beta']} | {v['f_coupled']:.4f} | "
            f"{v['f_pcl_N']:.4f} | {v['delta']:+.4f} | "
            f"[{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] | {v['significantly_lower']} |"
        ]
    lines += ["", "## Verdict (pre-registered rule)", ""]
    lines += [f"- {k}: {v}" for k, v in report["verdict"].items()]
    lines += ["", "## Exploratory: ln(B_eff - 1) ~ ln(beta/alpha)", ""]
    lines += [f"- {k}: {v}" for k, v in report["loglog"].items()]
    lines += ["", "## Exploratory: interpolated collapse across alpha", ""]
    gaps = report["interp_collapse"]
    if gaps:
        lines += [
            f"- comparisons: {len(gaps)}; "
            f"max gap {max(g['gap_log2'] for g in gaps):.2f}"
            f" bits; median {np.median([g['gap_log2'] for g in gaps]):.2f}"
        ]
        for g in gaps:
            lines += [
                f"  - a={g['alpha_a']} vs a={g['alpha_b']} at beta/alpha="
                f"{g['ratio']:.3g}: {g['gap_log2']:.2f} bits"
            ]
    else:
        lines += ["- no overlapping ratio ranges"]
    return "\n".join(lines) + "\n"


def make_figures(out_dir: Path, rows: list[dict]) -> None:
    """Plot B_eff and B_eff - 1 against beta/alpha (skipped without matplotlib)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = {0.05: "#2ca02c", 0.1: "#ff7f0e", 0.2: "#d62728"}
    for tag, shift in (("beff_vs_ratio", 0.0), ("beff_minus1_vs_ratio", 1.0)):
        fig, ax = plt.subplots(figsize=(6, 4))
        for alpha in ALPHAS:
            sel = [r for r in rows if r["alpha"] == alpha and r["beta"] > 0]
            xs = [r["ratio"] for r in sel]
            ys = [2 ** r["beff_log2"] - shift for r in sel]
            ax.plot(xs, ys, "-", color=colors[alpha], alpha=0.4)
            for r, x, y in zip(sel, xs, ys):
                mark = {"interp": "o", "lower": "^", "upper": "v"}[r["kind"]]
                ax.plot(x, y, mark, color=colors[alpha])
            ax.plot([], [], "o-", color=colors[alpha], label=f"a={alpha}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("beta / alpha")
        ax.set_ylabel("B_eff" if not shift else "B_eff - 1")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"{tag}.png", dpi=130)
        plt.close(fig)


def run_main(args: argparse.Namespace, rng) -> None:
    """Pre-registered analysis plus exploratory fits."""
    cal_cells = [c for d in args.calibration for c in load(d) if c["alpha"] in ALPHAS]
    new = load(args.coupled)
    old = [
        c
        for c in load(args.old_coupled)
        if c["alpha"] in ALPHAS and c["beta"] in OLD_BETAS
    ]
    cells = [c for c in new + old if c["theta"] == 0.98]
    cals = build_calibrations(cal_cells)
    mono_cal = [
        r
        for cal in cals.values()
        for r in e2.calibration_monotonicity(cal, rng, args.n_boot)
    ]
    results = {
        (c["alpha"], c["beta"]): e2.beff_cell(cals[c["alpha"]], c, rng, args.n_boot)
        for c in cells
    }
    mono, collapse, versus = e2.predictions(results, cals, cells, rng, args.n_boot)
    rows = beff_rows(cells, results)
    report = {
        "calibration": {
            str(a): {str(int(b)): float(m) for b, m in zip(c.batches, c.means())}
            for a, c in cals.items()
        },
        "calibration_raw_increases": [m for m in mono_cal if m["p_increase"] > 0.975],
        "cells": rows,
        "monotone": mono,
        "collapse": collapse,
        "versus": versus,
        "verdict": decide(mono, collapse, versus, rows, cells),
        "loglog": fit_loglog(rows, results, rng, args.n_boot),
        "interp_collapse": interpolated_collapse(rows),
    }
    make_figures(args.coupled / "figures", rows)
    (args.coupled / "analysis.json").write_text(json.dumps(report, indent=2))
    text = render(report)
    cal_lines = ["", "## Calibration used (mean F_lock)", ""]
    batches = sorted({int(b) for a in report["calibration"].values() for b in a})
    cal_lines += ["| B | " + " | ".join(f"a={a}" for a in report["calibration"]) + " |"]
    cal_lines += ["|---|" + "---|" * len(report["calibration"])]
    for b in batches:
        vals = [report["calibration"][a].get(str(b)) for a in report["calibration"]]
        cal_lines += [
            f"| {b} | "
            + " | ".join("-" if v is None else f"{v:.4f}" for v in vals)
            + " |"
        ]
    text += "\n".join(cal_lines) + "\n"
    (args.coupled / "analysis.md").write_text(text)
    print(text)


def sensitivity_block(label: str, cal_cells, cells, rng, n_boot) -> list[str]:
    """B_eff table of one sensitivity condition (alpha = 0.1)."""
    cal = e2.Calibration(0.1, cal_cells)
    lines = [f"### {label}", ""]
    lines += ["| beta | F_lock | B_eff | 95% CI |", "|---|---|---|---|"]
    for cell in sorted(cells, key=lambda c: c["beta"]):
        info = e2.beff_cell(cal, cell, rng, n_boot)
        lines += [
            f"| {cell['beta']} | {cell['f_lock'].mean():.4f} | "
            f"{e2.fmt_beff(info['x'], info['kind'])} | {e2.fmt_ci(info)} |"
        ]
    return lines + [""]


def run_sensitivity(args: argparse.Namespace, rng) -> None:
    """Theta in {0.9, 0.95} and N in {50, 1000} at alpha = 0.1."""
    sens = load(args.sensitivity_dir)
    base_cal = [c for d in args.calibration for c in load(d) if c["alpha"] == 0.1]
    base = [c for c in load(args.coupled) + load(args.old_coupled)]
    base = [
        c
        for c in base
        if c["alpha"] == 0.1 and c["beta"] in (0.001, 0.002, 0.005, 0.01)
    ]
    base = {c["beta"]: c for c in base}.values()
    lines = ["# E2d sensitivity (EXPLORATORY), alpha = 0.1", ""]
    lines += sensitivity_block(
        "theta = 0.98, N = 200 (reference)", base_cal, list(base), rng, args.n_boot
    )
    for theta in (0.9, 0.95):
        cal = [c for c in sens if c["name"].startswith(f"th{theta}_cal")]
        cpl = [c for c in sens if c["name"].startswith(f"th{theta}_b")]
        if cal and cpl:
            lines += sensitivity_block(f"theta = {theta}", cal, cpl, rng, args.n_boot)
    for n in (50, 1000):
        cpl = [c for c in sens if c["name"].startswith(f"N{n}_")]
        if cpl:
            lines += sensitivity_block(
                f"N = {n} (calibration of e2a/e2d, theta 0.98)",
                base_cal,
                cpl,
                rng,
                args.n_boot,
            )
    text = "\n".join(lines) + "\n"
    (args.sensitivity_dir / "analysis.md").write_text(text)
    print(text)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    results = Path("results")
    parser.add_argument(
        "--calibration",
        type=Path,
        nargs="+",
        default=[results / "e2a_pcl_calibration", results / "e2d_calibration_fine"],
    )
    parser.add_argument("--coupled", type=Path, default=results / "e2d_small_beta")
    parser.add_argument(
        "--old-coupled", type=Path, default=results / "e2b_coupled_grid"
    )
    parser.add_argument(
        "--sensitivity-dir", type=Path, default=results / "e2d_sensitivity"
    )
    parser.add_argument("--sensitivity", action="store_true")
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    (run_sensitivity if args.sensitivity else run_main)(args, rng)


if __name__ == "__main__":
    main()
