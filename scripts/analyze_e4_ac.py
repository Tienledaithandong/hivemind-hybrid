"""Analyse E4 research ideas Ac1 (H4) and Ac2 (H5) on the evaluation seed.

Reads ``results/e4_ac`` (Ac1, rate-matched control, Ac2, exploratory
baselines) and ``results/e3_success_signal`` (baseline ``success`` and
``neutral_matched``; identical config hash, hence identical per-run results),
and writes ``analysis_ac.{json,md}`` in ``results/e4_ac``.

Pre-registered rules (docs/03, sections 3-4; fixed before the evaluation data
were seen, see docs/04e3):

* Paired by run (common random numbers), delta = idea - comparator.
* Ac1 (H4) "improves" a cell iff t90 falls by >= 20% (one-sided test of
  H0: mean dlog(t90+1) >= log 0.8) AND F_lock is non-inferior (one-sided test
  of H0: dF_lock >= +0.03). Raw cell p = max of the two p-values (intersection-
  union). It is "rejected" in a cell iff either reverse test is significant
  (t90 reduction significantly < 20%, or F_lock significantly > +3 points).
* Ac2 (H5): (i) the paired log-ratio of t90(near zero) / t90(near one) of MCL
  must be smaller than that of CL (one-sided), (ii) t90 of MCL in the
  low-reward environment must be lower than CL at non-inferior F_lock. F_lock
  non-inferiority (+0.03) must hold in all three environments.
* Environment verdict: supported if all 4 cells improve, rejected if none
  does, otherwise mixed. Overall verdict: supported if all 3 environments are
  supported, rejected if all 3 are rejected, otherwise mixed.
* Normal approximation on the per-run paired differences (runs are the
  independent units); 95% bootstrap CIs are reported. Holm is applied within
  each (idea, comparator) family; family sizes are in the output. Raw p-values
  are stored so a merged analysis can apply Holm across all ideas.
* t90 is right-censored at T; if > 5% of the runs of an arm are censored the
  t90 tests of that cell are flagged not evaluable.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
import yaml

from analyze_e3 import bootstrap_mean_ci, holm

NORMAL = NormalDist()
ENVS = ("near zero", "evenly spaced", "near one")
MAIN_CELLS = [(a, b) for a in (0.05, 0.1) for b in (0.05, 0.2)]
SMALL_BETA = (0.002, 0.01)
T90_TARGET = math.log(0.8)  # H4: at least 20% faster
LOCK_MARGIN = 0.03
MAX_CENSORED = 0.05


def role_of(config: dict) -> str | None:
    """Map a stored config to a role name (None if not used here)."""
    rl, coupling = config["rl"]["name"], config["coupling"]["name"]
    table = {
        ("cl", "success"): "baseline",
        ("cl", "neutral_matched"): "neutral_matched",
        ("cl", "constant_rate"): "ratematched",
        ("cl", "fermi_ema"): "ac1",
        ("mcl", "success"): "ac2",
    }
    return table.get((rl, coupling))


def load_cells(roots: list[Path]) -> dict[tuple, dict]:
    """Return ``{(role, preset, alpha, beta): arrays}``; later roots win."""
    cells: dict[tuple, dict] = {}
    for root in roots:
        for directory in sorted(root.glob("*__*")):
            if not (directory / "metrics.json").exists():
                continue
            config = yaml.safe_load((directory / "config.yaml").read_text())
            role = role_of(config)
            if role is None:
                continue
            data = np.load(directory / "per_run.npz")
            key = (
                role,
                config["env"]["preset"],
                config["rl"]["alpha"],
                config["coupling"]["beta"],
            )
            cells[key] = {
                "f_lock": data["f_lock"].astype(np.float64),
                "f_ok": data["f_ok"].astype(np.float64),
                "t90": data["t90"].astype(np.float64),
                "censored": data["t90_censored"].astype(bool),
                "params": {
                    "rl": config["rl"]["params"],
                    "coupling": config["coupling"]["params"],
                },
                "source": root.name,
            }
    return cells


def p_below(mean: float, se: float, target: float) -> float:
    """One-sided p of H0: delta >= target (small when mean << target)."""
    return float(NORMAL.cdf((mean - target) / max(se, 1e-12)))


def p_above(mean: float, se: float, target: float) -> float:
    """One-sided p of H0: delta <= target (small when mean >> target)."""
    return float(1.0 - NORMAL.cdf((mean - target) / max(se, 1e-12)))


def summarise(diff: np.ndarray, n_boot: int) -> dict:
    """Mean, SE and bootstrap CI of a paired difference."""
    low, high = bootstrap_mean_ci(diff, n_boot)
    return {
        "mean": float(diff.mean()),
        "se": float(diff.std(ddof=1) / np.sqrt(len(diff))),
        "ci_low": low,
        "ci_high": high,
    }


def compare(idea: dict, other: dict, n_boot: int) -> dict:
    """Paired idea-vs-comparator statistics for one cell."""
    dlog = np.log(idea["t90"] + 1.0) - np.log(other["t90"] + 1.0)
    dlock = idea["f_lock"] - other["f_lock"]
    t90 = summarise(dlog, n_boot)
    lock = summarise(dlock, n_boot)
    t90["rel_change"] = float(math.exp(t90["mean"]) - 1.0)
    t90["rel_ci"] = [math.exp(t90["ci_low"]) - 1.0, math.exp(t90["ci_high"]) - 1.0]
    t90["t90_idea"] = float(idea["t90"].mean())
    t90["t90_other"] = float(other["t90"].mean())
    # H4-style tests (effect threshold 20%) and plain "faster" test (H5).
    t90["p_faster20"] = p_below(t90["mean"], t90["se"], T90_TARGET)
    t90["p_not_20"] = p_above(t90["mean"], t90["se"], T90_TARGET)
    t90["p_faster"] = p_below(t90["mean"], t90["se"], 0.0)
    lock["f_ok_idea"] = float(idea["f_ok"].mean())
    lock["f_ok_other"] = float(other["f_ok"].mean())
    lock["f_idea"] = float(idea["f_lock"].mean())
    lock["f_other"] = float(other["f_lock"].mean())
    lock["p_noninf"] = p_below(lock["mean"], lock["se"], LOCK_MARGIN)
    lock["p_worse"] = p_above(lock["mean"], lock["se"], LOCK_MARGIN)
    cens = (float(idea["censored"].mean()), float(other["censored"].mean()))
    return {
        "t90": t90,
        "f_lock": lock,
        "censored": cens,
        "t90_evaluable": bool(max(cens) <= MAX_CENSORED),
        "p_improve20": max(t90["p_faster20"], lock["p_noninf"]),
        "p_improve": max(t90["p_faster"], lock["p_noninf"]),
        "p_reject": min(t90["p_not_20"], lock["p_worse"]),
    }


def h4_rows(cells: dict, n_boot: int) -> list[dict]:
    """Ac1 against baseline, neutral_matched and the rate-matched control."""
    rows = []
    for comparator in ("baseline", "neutral_matched", "ratematched"):
        for env in ENVS:
            for alpha, beta in MAIN_CELLS:
                idea = cells[("ac1", env, alpha, beta)]
                other = cells[(comparator, env, alpha, beta)]
                row = {
                    "idea": "ac1",
                    "comparator": comparator,
                    "preset": env,
                    "alpha": alpha,
                    "beta": beta,
                    "params": idea["params"]["coupling"],
                    **compare(idea, other, n_boot),
                }
                rows.append(row)
    return rows


def h5_rows(cells: dict, n_boot: int) -> tuple[list[dict], list[dict]]:
    """Ac2 vs CL per environment, and the near-zero/near-one ratio test."""
    per_env, ratio = [], []
    for alpha, beta in MAIN_CELLS:
        for env in ENVS:
            idea = cells[("ac2", env, alpha, beta)]
            other = cells[("baseline", env, alpha, beta)]
            per_env.append(
                {
                    "idea": "ac2",
                    "comparator": "baseline",
                    "preset": env,
                    "alpha": alpha,
                    "beta": beta,
                    "params": idea["params"]["rl"],
                    **compare(idea, other, n_boot),
                }
            )
        gaps = {}
        for method in ("ac2", "baseline"):
            low = np.log(cells[(method, "near zero", alpha, beta)]["t90"] + 1.0)
            high = np.log(cells[(method, "near one", alpha, beta)]["t90"] + 1.0)
            gaps[method] = low - high
        diff = gaps["ac2"] - gaps["baseline"]
        stats = summarise(diff, n_boot)
        stats["ratio_mcl"] = float(
            cells[("ac2", "near zero", alpha, beta)]["t90"].mean()
            / cells[("ac2", "near one", alpha, beta)]["t90"].mean()
        )
        stats["ratio_cl"] = float(
            cells[("baseline", "near zero", alpha, beta)]["t90"].mean()
            / cells[("baseline", "near one", alpha, beta)]["t90"].mean()
        )
        stats["p_smaller"] = p_below(stats["mean"], stats["se"], 0.0)
        # Intended reading of H5(i): is the *size* of the gap smaller?
        stats["gap_mcl"] = float(gaps["ac2"].mean())
        stats["gap_cl"] = float(gaps["baseline"].mean())
        stats["abs_gap_diff"] = abs(stats["gap_mcl"]) - abs(stats["gap_cl"])
        picks = np.random.default_rng(0).integers(
            0, len(diff), size=(n_boot, len(diff))
        )
        boot = np.abs(gaps["ac2"][picks].mean(1)) - np.abs(
            gaps["baseline"][picks].mean(1)
        )
        stats["abs_gap_ci"] = [float(x) for x in np.quantile(boot, [0.025, 0.975])]
        stats["p_abs_gap_smaller"] = float((boot >= 0).mean())
        envs = [r for r in per_env if (r["alpha"], r["beta"]) == (alpha, beta)]
        stats["p_noninf_all_envs"] = max(r["f_lock"]["p_noninf"] for r in envs)
        stats["p_cell"] = max(stats["p_smaller"], stats["p_noninf_all_envs"])
        stats["p_reject"] = min(
            p_above(stats["mean"], stats["se"], 0.0),
            min(r["f_lock"]["p_worse"] for r in envs),
        )
        stats["alpha"], stats["beta"] = alpha, beta
        ratio.append(stats)
    return per_env, ratio


def exploratory_rows(cells: dict, n_boot: int) -> list[dict]:
    """Small-beta regime (outside the plan): where F_lock has signal."""
    rows = []
    for beta in SMALL_BETA:
        env, alpha = "evenly spaced", 0.1
        baseline = cells.get(("baseline", env, alpha, beta))
        if baseline is None:
            continue
        for idea in ("ac1", "ratematched", "ac2"):
            key = (idea, env, alpha, beta)
            if key not in cells:
                continue
            rows.append(
                {
                    "idea": idea,
                    "comparator": "baseline",
                    "preset": env,
                    "alpha": alpha,
                    "beta": beta,
                    **compare(cells[key], baseline, n_boot),
                }
            )
        if ("ac1", env, alpha, beta) in cells:
            rows.append(
                {
                    "idea": "ac1",
                    "comparator": "ratematched",
                    "preset": env,
                    "alpha": alpha,
                    "beta": beta,
                    **compare(
                        cells[("ac1", env, alpha, beta)],
                        cells[("ratematched", env, alpha, beta)],
                        n_boot,
                    ),
                }
            )
    return rows


def apply_holm(rows: list[dict], key: str, family: str) -> None:
    """Add Holm-adjusted ``<key>_holm`` and the family label to ``rows``."""
    adjusted = holm([r[key] for r in rows])
    for row, value in zip(rows, adjusted):
        row[f"{key}_holm"] = value
        row["holm_family"] = f"{family} (n={len(rows)})"


def classify(row: dict, level: float = 0.05) -> str:
    """Per-cell status for Ac1 from Holm-adjusted p-values."""
    if not row["t90_evaluable"]:
        return "not evaluable"
    if row["p_improve20_holm"] < level:
        return "improves"
    if row["p_reject_holm"] < level:
        return "rejected"
    return "inconclusive"


def env_verdict(statuses: list[str]) -> str:
    """Pre-registered per-environment aggregation of cell statuses."""
    if all(s == "improves" for s in statuses):
        return "supported"
    if not any(s == "improves" for s in statuses):
        return "rejected"
    return "mixed"


def overall(verdicts: dict[str, str]) -> str:
    """Overall verdict from the three environment verdicts."""
    values = set(verdicts.values())
    if values == {"supported"}:
        return "SUPPORTED"
    if values == {"rejected"}:
        return "REJECTED"
    return "MIXED"


def gap_verdict(ratio: list[dict]) -> str:
    """Intended reading of H5(i): the near-zero/near-one gap must shrink."""
    if all(r["abs_gap_ci"][1] < 0 for r in ratio):
        return "SUPPORTED"
    if all(r["abs_gap_ci"][0] > 0 for r in ratio):
        return "REJECTED (gap larger than CL in every cell)"
    return "MIXED"


def fmt_rel(t90: dict) -> str:
    """Format the relative t90 change with its CI."""
    low, high = t90["rel_ci"]
    return f"{t90['rel_change']:+.1%} [{low:+.1%}, {high:+.1%}]"


def render(out: dict) -> str:
    """Markdown report."""
    lines = [
        "# E4 Ac1/Ac2 evaluation (seed 0, R=200, N=200), paired CRN",
        "",
        "rel = relative change of t90 (idea vs comparator), 95% bootstrap CI; "
        "dF = F_lock difference. Status uses Holm within the family shown.",
        "",
    ]
    for comparator, block in out["h4"].items():
        lines += [
            f"## Ac1 vs {comparator}: {block['verdict']}",
            "",
            "env verdicts: "
            + ", ".join(f"{k}: {v}" for k, v in block["env_verdicts"].items()),
            "",
            "| env | a | b | t90 idea / cmp | rel t90 | F_lock idea / cmp | dF "
            "| cens | p_improve20 raw | Holm | status |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in block["rows"]:
            t, f = r["t90"], r["f_lock"]
            lines.append(
                f"| {r['preset']} | {r['alpha']} | {r['beta']} "
                f"| {t['t90_idea']:.0f} / {t['t90_other']:.0f} | {fmt_rel(t)} "
                f"| {f['f_idea']:.3f} / {f['f_other']:.3f} | {f['mean']:+.4f} "
                f"| {r['censored'][0]:.2f}/{r['censored'][1]:.2f} "
                f"| {r['p_improve20']:.2g} | {r['p_improve20_holm']:.2g} "
                f"| {r['status']} |"
            )
        lines.append("")
    h5 = out["h5"]
    lines += [
        f"## Ac2 vs CL (H5): literal rule {h5['verdict']}; intended reading "
        f"(smaller gap): {h5['verdict_intended_gap']}",
        "",
        "### (i) t90(near zero)/t90(near one)",
        "",
        "| a | b | ratio MCL | ratio CL | dlog-gap (MCL-CL) [CI] | p_smaller "
        "| p_cell raw | Holm | status (literal rule) "
        "| abs-gap diff [CI] (intended reading) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in h5["ratio"]:
        lines.append(
            f"| {r['alpha']} | {r['beta']} | {r['ratio_mcl']:.2f} "
            f"| {r['ratio_cl']:.2f} | {r['mean']:+.3f} "
            f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {r['p_smaller']:.2g} "
            f"| {r['p_cell']:.2g} | {r['p_cell_holm']:.2g} | {r['status']} "
            f"| {r['abs_gap_diff']:+.3f} [{r['abs_gap_ci'][0]:+.3f}, "
            f"{r['abs_gap_ci'][1]:+.3f}] |"
        )
    lines += [
        "",
        "### (ii) per environment, Ac2 vs CL",
        "",
        "| env | a | b | t90 MCL / CL | rel t90 | F_lock MCL / CL | dF "
        "| cens | p_improve raw | Holm | status |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in h5["per_env"]:
        t, f = r["t90"], r["f_lock"]
        lines.append(
            f"| {r['preset']} | {r['alpha']} | {r['beta']} "
            f"| {t['t90_idea']:.0f} / {t['t90_other']:.0f} | {fmt_rel(t)} "
            f"| {f['f_idea']:.3f} / {f['f_other']:.3f} | {f['mean']:+.4f} "
            f"| {r['censored'][0]:.2f}/{r['censored'][1]:.2f} "
            f"| {r['p_improve']:.2g} | {r['p_improve_holm']:.2g} | {r['status']} |"
        )
    lines += ["", "## Exploratory (outside the plan): small beta, alpha=0.1", ""]
    lines += [
        "| idea | comparator | b | t90 idea / cmp | rel t90 | F_lock idea / cmp "
        "| dF [CI] | cens |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in out["exploratory"]:
        t, f = r["t90"], r["f_lock"]
        lines.append(
            f"| {r['idea']} | {r['comparator']} | {r['beta']} "
            f"| {t['t90_idea']:.0f} / {t['t90_other']:.0f} | {fmt_rel(t)} "
            f"| {f['f_idea']:.3f} / {f['f_other']:.3f} "
            f"| {f['mean']:+.4f} [{f['ci_low']:+.4f}, {f['ci_high']:+.4f}] "
            f"| {r['censored'][0]:.2f}/{r['censored'][1]:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Run the analysis and write the report files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e3", type=Path, default=Path("results/e3_success_signal"))
    parser.add_argument("--root", type=Path, default=Path("results/e4_ac"))
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    cells = load_cells([args.e3, args.root])
    h4 = h4_rows(cells, args.n_boot)
    per_env, ratio = h5_rows(cells, args.n_boot)

    out: dict = {"h4": {}, "h5": {}}
    for comparator in ("baseline", "neutral_matched", "ratematched"):
        rows = [r for r in h4 if r["comparator"] == comparator]
        for key in ("p_improve20", "p_reject"):
            apply_holm(rows, key, f"ac1 vs {comparator}")
        for r in rows:
            r["status"] = classify(r)
        verdicts = {
            env: env_verdict([r["status"] for r in rows if r["preset"] == env])
            for env in ENVS
        }
        out["h4"][comparator] = {
            "rows": rows,
            "env_verdicts": verdicts,
            "verdict": overall(verdicts),
            "family_size": len(rows),
        }
    apply_holm(per_env, "p_improve", "ac2 vs baseline per env")
    apply_holm(per_env, "p_reject", "ac2 vs baseline per env")
    apply_holm(ratio, "p_cell", "ac2 ratio")
    apply_holm(ratio, "p_reject", "ac2 ratio")
    for r in ratio:
        ok = r["p_cell_holm"] < 0.05
        r["status"] = (
            "improves"
            if ok
            else ("rejected" if r["p_reject_holm"] < 0.05 else "inconclusive")
        )
    for r in per_env:
        if not r["t90_evaluable"]:
            r["status"] = "not evaluable"
        elif r["p_improve_holm"] < 0.05:
            r["status"] = "improves"
        elif r["p_reject_holm"] < 0.05:
            r["status"] = "rejected"
        else:
            r["status"] = "inconclusive"
    statuses = [r["status"] for r in ratio]
    out["h5"] = {
        "ratio": ratio,
        "per_env": per_env,
        "verdict": overall(
            {
                "ratio": env_verdict(statuses),
                "low_reward": env_verdict(
                    [r["status"] for r in per_env if r["preset"] == "near zero"]
                ),
            }
        ),
        "verdict_literal": None,
        "verdict_intended_gap": gap_verdict(ratio),
        "family_sizes": {"ratio": len(ratio), "per_env": len(per_env)},
    }
    out["h5"]["verdict_literal"] = out["h5"]["verdict"]
    out["exploratory"] = exploratory_rows(cells, args.n_boot)
    out["holm_ready"] = [
        {
            "idea": r["idea"],
            "comparator": r["comparator"],
            "preset": r["preset"],
            "alpha": r["alpha"],
            "beta": r["beta"],
            "p_raw": r["p_improve20"] if r["idea"] == "ac1" else r["p_improve"],
            "criterion": "t90 >=20% faster & dF_lock<=+0.03"
            if r["idea"] == "ac1"
            else "t90 faster & dF_lock<=+0.03",
        }
        for r in h4 + per_env
    ] + [
        {
            "idea": "ac2",
            "comparator": "baseline (ratio near zero / near one)",
            "preset": "near zero vs near one",
            "alpha": r["alpha"],
            "beta": r["beta"],
            "p_raw": r["p_cell"],
            "criterion": "smaller t90 ratio & dF_lock<=+0.03 in all envs",
        }
        for r in ratio
    ]
    (args.root / "analysis_ac.json").write_text(json.dumps(out, indent=2))
    text = render(out)
    (args.root / "analysis_ac.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
