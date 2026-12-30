"""Analyse E3 (H3): is the "success" signal in imitation irrelevant?.

Reads ``results/e3_success_signal/*/`` and writes ``analysis.json``,
``analysis.md`` and (if matplotlib exists) ``figures/e3_forest.png``.

Pre-registered (docs/03_experiment_plan.md, E3): runs are paired by common
random numbers (same seed, same run index), delta = success - comparator, and
equivalence is tested with TOST against the margins |dF_lock| < 0.05 and
|dlog t90| < 0.15. H3 is rejected if ``success`` differs from
``neutral_matched`` beyond a margin in ANY environment.

Choices made here (fixed before looking at the numbers; see docs/04d):
* Test statistic: mean paired difference over runs, normal approximation with
  its standard error (runs are the independent units); a 95% percentile
  bootstrap CI is reported alongside.
* TOST p = max of the two one-sided p-values. "Beyond margin" is the reverse
  test H0: |delta| <= margin (p = min over the two one-sided tests).
* Holm correction within each family: (comparator, metric), 12 cells each.
* t90 is right-censored at T. If more than ``--max-censored`` of the runs are
  censored in either arm of a cell, the t90 test is declared not evaluable
  there; a bound analysis (censored runs set to T, which can only shrink the
  log-difference) is still reported.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import yaml

MARGIN = {"f_lock": 0.05, "log_t90": 0.15}
RULES = ("success", "neutral_matched", "anti")
COMPARATORS = ("neutral_matched", "anti")
NORMAL = NormalDist()


def load_cells(root: Path) -> dict[tuple, dict]:
    """Return ``{(rule, preset, alpha, beta): per-run arrays}``."""
    cells = {}
    for directory in sorted(root.glob("*__*")):
        if not (directory / "metrics.json").exists():
            continue
        with open(directory / "config.yaml", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        data = np.load(directory / "per_run.npz")
        key = (
            config["coupling"]["name"],
            config["env"]["preset"],
            config["rl"]["alpha"],
            config["coupling"]["beta"],
        )
        cells[key] = {
            "f_lock": data["f_lock"].astype(np.float64),
            "f_ok": data["f_ok"].astype(np.float64),
            "t90": data["t90"].astype(np.float64),
            "censored": data["t90_censored"].astype(bool),
            "steps": yaml_steps(config),
        }
    return cells


def yaml_steps(config: dict) -> int:
    """Return the number of simulation steps of a stored config."""
    train = config["train"]
    if train.get("steps") is not None:
        return int(train["steps"])
    return int(np.ceil(train["horizon_c"] / config["rl"]["alpha"]))


def bootstrap_mean_ci(
    values: np.ndarray, n_boot: int, seed: int = 0
) -> tuple[float, float]:
    """95% percentile bootstrap CI of the mean over runs."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(values), size=(n_boot, len(values)))
    low, high = np.quantile(values[picks].mean(axis=1), [0.025, 0.975])
    return float(low), float(high)


def paired_tests(diff: np.ndarray, margin: float, n_boot: int) -> dict:
    """Paired mean, SE, CIs, TOST p and 'beyond margin' p for ``diff``."""
    mean = float(diff.mean())
    se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    se = max(se, 1e-12)
    p_low = 1.0 - NORMAL.cdf((mean + margin) / se)  # H0: delta <= -margin
    p_high = NORMAL.cdf((mean - margin) / se)  # H0: delta >= +margin
    p_beyond_up = 1.0 - NORMAL.cdf((mean - margin) / se)  # H0: delta <= margin
    p_beyond_dn = NORMAL.cdf((mean + margin) / se)  # H0: delta >= -margin
    low, high = bootstrap_mean_ci(diff, n_boot)
    return {
        "mean": mean,
        "se": se,
        "ci_low": low,
        "ci_high": high,
        "p_tost": float(max(p_low, p_high)),
        "p_beyond": float(min(p_beyond_up, p_beyond_dn)),
    }


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values."""
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def compare(cells: dict, comparator: str, key: tuple, args: argparse.Namespace) -> dict:
    """Paired success-vs-comparator results of one (preset, alpha, beta) cell."""
    base = cells[("success",) + key]
    other = cells[(comparator,) + key]
    out = {"comparator": comparator, "preset": key[0], "alpha": key[1], "beta": key[2]}
    out["f_lock_success"] = float(base["f_lock"].mean())
    out["f_lock_other"] = float(other["f_lock"].mean())
    out["f_lock"] = paired_tests(
        base["f_lock"] - other["f_lock"], MARGIN["f_lock"], args.n_boot
    )

    # Exploratory, not part of the verdict: share of agents on the best arm.
    ok_diff = base["f_ok"] - other["f_ok"]
    low, high = bootstrap_mean_ci(ok_diff, args.n_boot)
    out["d_f_ok"] = {"mean": float(ok_diff.mean()), "ci_low": low, "ci_high": high}

    cens_s, cens_o = float(base["censored"].mean()), float(other["censored"].mean())
    out["censored_success"], out["censored_other"] = cens_s, cens_o
    # Bound analysis: censored t90 is replaced by T (a lower bound of t90).
    log_diff = np.log(base["t90"] + 1.0) - np.log(other["t90"] + 1.0)
    both = ~(base["censored"] | other["censored"])
    out["n_both_uncensored"] = int(both.sum())
    evaluable = max(cens_s, cens_o) <= args.max_censored
    out["t90_evaluable"] = bool(evaluable)
    out["log_t90"] = paired_tests(log_diff, MARGIN["log_t90"], args.n_boot)
    if both.sum() > 10:
        out["log_t90_uncensored_only"] = paired_tests(
            log_diff[both], MARGIN["log_t90"], args.n_boot
        )
    return out


def classify(row: dict, metric: str, level: float = 0.05) -> str:
    """Equivalent / beyond margin / inconclusive from Holm-adjusted p-values."""
    test = row[metric]
    if test["p_tost_holm"] < level:
        return "equivalent"
    if test["p_beyond_holm"] < level:
        return "beyond margin"
    return "inconclusive"


def run_family(rows: list[dict], metric: str, comparator: str) -> None:
    """Add Holm-adjusted p-values for one (comparator, metric) family."""
    family = [r for r in rows if r["comparator"] == comparator]
    if metric == "log_t90":
        family = [r for r in family if r["t90_evaluable"]]
    for name in ("p_tost", "p_beyond"):
        adjusted = holm([r[metric][name] for r in family])
        for row, value in zip(family, adjusted):
            row[metric][f"{name}_holm"] = value
    for row in rows:
        if row["comparator"] == comparator:
            ok = "p_tost_holm" in row[metric]
            row[metric]["status"] = classify(row, metric) if ok else "not evaluable"


def verdict(rows: list[dict], comparator: str) -> dict:
    """Apply the pre-registered rejection rule for one comparator."""
    chosen = [r for r in rows if r["comparator"] == comparator]
    statuses = {m: [r[m]["status"] for r in chosen] for m in ("f_lock", "log_t90")}
    beyond = [
        {"preset": r["preset"], "alpha": r["alpha"], "beta": r["beta"], "metric": m}
        for r in chosen
        for m in ("f_lock", "log_t90")
        if r[m]["status"] == "beyond margin"
    ]
    all_eq = all(s == "equivalent" for v in statuses.values() for s in v)
    if beyond:
        text = "H3 REJECTED" if comparator == "neutral_matched" else "DIFFERS"
    elif all_eq:
        text = "H3 SUPPORTED" if comparator == "neutral_matched" else "EQUIVALENT"
    else:
        text = "INCONCLUSIVE"
    return {"verdict": text, "beyond_margin": beyond, "statuses": statuses}


def render_markdown(rows: list[dict], verdicts: dict, args) -> str:
    """Human-readable report."""
    lines = [
        "# E3 analysis (H3): paired success vs control, CRN",
        "",
        f"Margins: |dF_lock| < {MARGIN['f_lock']}, |dlog t90| < {MARGIN['log_t90']}. "
        "delta = success - comparator. Holm within (comparator, metric) family. "
        f"t90 evaluable only if censored fraction <= {args.max_censored:.0%} in "
        "both arms (log(t90+1), censored set to T = lower bound).",
        "",
    ]
    for comparator in COMPARATORS:
        lines += [
            f"## success vs {comparator}: **{verdicts[comparator]['verdict']}**",
            "",
            "| env | alpha | beta | F_lock succ | F_lock cmp | dF_lock [95% CI] "
            "| status | dF_ok (expl.) | cens succ/cmp | dlog t90 [95% CI] | status |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in (x for x in rows if x["comparator"] == comparator):
            f, t = r["f_lock"], r["log_t90"]
            lines.append(
                f"| {r['preset']} | {r['alpha']} | {r['beta']} "
                f"| {r['f_lock_success']:.3f} | {r['f_lock_other']:.3f} "
                f"| {f['mean']:+.4f} [{f['ci_low']:+.4f}, {f['ci_high']:+.4f}] "
                f"| {f['status']} | {r['d_f_ok']['mean']:+.3f} "
                f"| {r['censored_success']:.2f}/{r['censored_other']:.2f} "
                f"| {t['mean']:+.3f} [{t['ci_low']:+.3f}, {t['ci_high']:+.3f}] "
                f"| {t['status']} |"
            )
        lines.append("")
    return "\n".join(lines)


def make_figure(rows: list[dict], path: Path) -> None:
    """Forest plot of paired deltas with the equivalence margins shaded."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    colours = {"neutral_matched": "#1f77b4", "anti": "#d55e00"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 7), sharey=True)
    labels = sorted({(r["preset"], r["alpha"], r["beta"]) for r in rows})
    for ax, metric, title in zip(
        axes, ("f_lock", "log_t90"), ("dF_lock", "dlog t90 (bound)")
    ):
        margin = MARGIN[metric]
        ax.axvspan(-margin, margin, color="#dddddd", zorder=0)
        ax.axvline(0, color="black", lw=0.8)
        for i, label in enumerate(labels):
            for j, comp in enumerate(COMPARATORS):
                r = next(
                    x
                    for x in rows
                    if x["comparator"] == comp
                    and (x["preset"], x["alpha"], x["beta"]) == label
                )
                m = r[metric]
                y = i + (j - 0.5) * 0.3
                ax.errorbar(
                    m["mean"],
                    y,
                    xerr=[[m["mean"] - m["ci_low"]], [m["ci_high"] - m["mean"]]],
                    fmt="o",
                    color=colours[comp],
                    label=comp if i == 0 else None,
                    ms=4,
                )
        ax.set_title(f"{title}: success - comparator")
    axes[0].set_yticks(range(len(labels)))
    axes[0].set_yticklabels([f"{p}, a={a}, b={b}" for p, a, b in labels], fontsize=8)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)


def main() -> None:
    """Run the analysis and write the report files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/e3_success_signal"))
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--max-censored", type=float, default=0.05)
    args = parser.parse_args()

    cells = load_cells(args.root)
    keys = sorted({k[1:] for k in cells})
    missing = [(r, k) for k in keys for r in RULES if (r,) + k not in cells]
    if missing:
        raise SystemExit(f"missing cells: {missing[:3]} ... ({len(missing)})")

    rows = [compare(cells, c, k, args) for c in COMPARATORS for k in keys]
    for comparator in COMPARATORS:
        for metric in ("f_lock", "log_t90"):
            run_family(rows, metric, comparator)
    verdicts = {c: verdict(rows, c) for c in COMPARATORS}

    out = {"margins": MARGIN, "rows": rows, "verdicts": verdicts}
    (args.root / "analysis.json").write_text(json.dumps(out, indent=2))
    text = render_markdown(rows, verdicts, args)
    (args.root / "analysis.md").write_text(text + "\n")
    make_figure(rows, args.root / "figures" / "e3_forest.png")
    print(text)


if __name__ == "__main__":
    main()
