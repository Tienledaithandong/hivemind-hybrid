"""Analyse the heuristic E4 ideas (Hu1 beta annealing, Hu2 probability floor).

Reads ``results/e4_hu/`` (evaluation, seed 0) and, for the pre-registered
matrix, reuses the constant-beta ``success`` baselines of
``results/e3_success_signal`` (matched by config hash). Writes
``results/e4_hu/analysis_hu.{json,md}``.

Rules fixed BEFORE the evaluation data were produced (docs/03 section 3-4 and
docs/04e2); thresholds that docs/03 does not state numerically are our choice:

* Paired comparison by common random numbers (same seed, same run index),
  delta = idea - baseline, over the 200 runs (the independent units).
* Non-inferiority on F_lock: delta F_lock <= +0.03 (docs/03 section 4).
* t90 tolerance (Hu2 rejection rule, docs/03): delta log t90 <= log 1.15.
* Effect thresholds used for "improvement": F_lock reduction > 0 (CI excludes
  0) and t90 reduction of at least 5% (delta log t90 <= -0.05; our choice).
* t90 is right-censored at T. If more than 5% of the runs are censored in
  either arm, the t90 tests of the cell are "not evaluable" and enter every
  composite p-value as 1 (conservative).
* Hu1 "improvement" = Pareto improvement over the best constant beta of the
  same horizon: (F_lock reduced and t90 within tolerance) or (t90 reduced and
  F_lock non-inferior). Composite p = min over the two branches of the max of
  the component p-values (intersection-union).
* Hu2 "supported" in a cell = F_lock reduced and t90 within tolerance.
  Rejection rule: F_lock not reduced, or t90 increased by more than 15%.
* (idea, environment) p-value = max over the cells (alpha, beta) of that
  environment (improvement must hold in every cell). Holm is applied within
  each family (set, idea) over environments, and ALSO over all main-matrix
  (idea, environment) pairs; family sizes are written in the output.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import yaml

from hivemind.config import Config

ROOT = Path(__file__).resolve().parents[1]
NORMAL = NormalDist()
MARGIN_F = 0.03
TOL_LOG_T90 = math.log(1.15)
EFFECT_LOG_T90 = -0.05
MAX_CENSORED = 0.05
HEADROOM = 0.01  # a Hu2 cell has F_lock headroom if baseline F_lock >= 1 point
LEVEL = 0.05
ENVS = ("near zero", "evenly spaced", "near one")


def _load_e3():
    spec = importlib.util.spec_from_file_location(
        "analyze_e3", ROOT / "scripts" / "analyze_e3.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


E3 = _load_e3()


def cdf(x: float) -> float:
    """Return the standard normal cdf at ``x``."""
    return NORMAL.cdf(x)


def one_sided(mean: float, se: float, bound: float) -> float:
    """p-value of H0: delta >= bound (small when delta is below ``bound``)."""
    return float(cdf((mean - bound) / max(se, 1e-12)))


def load_run(directory: Path) -> dict[str, Any]:
    """Config dict and per-run arrays of one result directory."""
    config = yaml.safe_load((directory / "config.yaml").read_text())
    data = np.load(directory / "per_run.npz")
    return {
        "dir": directory,
        "config": config,
        "f_lock": data["f_lock"].astype(np.float64),
        "f_ok": data["f_ok"].astype(np.float64),
        "f_undecided": data["f_undecided"].astype(np.float64),
        "p_opt_final": data["p_opt_final"].astype(np.float64),
        "t90": data["t90"].astype(np.float64),
        "censored": data["t90_censored"].astype(bool),
    }


def index_by_hash(roots: list[Path]) -> dict[str, Path]:
    """Map hash8 -> directory for all finished runs below ``roots``."""
    found: dict[str, Path] = {}
    for root in roots:
        for directory in sorted(root.glob("*__*")):
            if (directory / "metrics.json").exists():
                found.setdefault(directory.name.rsplit("__", 1)[1], directory)
    return found


def baseline_config(config: dict, beta: float) -> Config:
    """Constant-beta ``success`` baseline of the same environment and horizon."""
    data = json.loads(json.dumps(config))
    data["coupling"].update({"name": "success", "beta": beta, "schedule": "constant"})
    data["coupling"].pop("schedule_params", None)
    data["constraint"] = {"name": "none", "params": {}}
    return Config.from_dict(data)


def idea_of(config: dict) -> str:
    """Hu1, Hu2 (primary), Hu2x (relaxed theta) or Hu2s (eps < 1e-4)."""
    if config["coupling"].get("schedule", "constant") == "exp_decay":
        return "hu1"
    if config["constraint"]["name"] == "prob_floor":
        if config["theta"] < 0.98:
            return "hu2x"
        eps = config["constraint"]["params"].get("eps", 1e-3)
        return "hu2s" if eps < 1e-4 else "hu2"
    return "baseline"


def paired_cell(idea: dict, base: dict, n_boot: int) -> dict[str, Any]:
    """All paired statistics of one idea cell against one baseline cell."""
    d_f = idea["f_lock"] - base["f_lock"]
    d_t = np.log(idea["t90"] + 1.0) - np.log(base["t90"] + 1.0)
    f_stats = E3.paired_tests(d_f, MARGIN_F, n_boot)
    t_stats = E3.paired_tests(d_t, TOL_LOG_T90, n_boot)
    cens_i, cens_b = float(idea["censored"].mean()), float(base["censored"].mean())
    evaluable = max(cens_i, cens_b) <= MAX_CENSORED
    p_t_red = one_sided(t_stats["mean"], t_stats["se"], EFFECT_LOG_T90)
    p_t_tol = one_sided(t_stats["mean"], t_stats["se"], TOL_LOG_T90)
    pvals = {
        "f_reduce": one_sided(f_stats["mean"], f_stats["se"], 0.0),
        "f_noninf": one_sided(f_stats["mean"], f_stats["se"], MARGIN_F),
        "t_reduce": p_t_red if evaluable else 1.0,
        "t_tol": p_t_tol if evaluable else 1.0,
    }
    return {
        "f_lock_idea": float(idea["f_lock"].mean()),
        "f_lock_base": float(base["f_lock"].mean()),
        "d_f_lock": {k: f_stats[k] for k in ("mean", "se", "ci_low", "ci_high")},
        "d_log_t90": {k: t_stats[k] for k in ("mean", "se", "ci_low", "ci_high")},
        "f_ok_idea": float(idea["f_ok"].mean()),
        "f_ok_base": float(base["f_ok"].mean()),
        "f_undecided_idea": float(idea["f_undecided"].mean()),
        "f_undecided_base": float(base["f_undecided"].mean()),
        "p_opt_final_idea": float(idea["p_opt_final"].mean()),
        "p_opt_final_base": float(base["p_opt_final"].mean()),
        "t90_idea": float(idea["t90"].mean()),
        "t90_base": float(base["t90"].mean()),
        "t90_ratio": float(math.exp(t_stats["mean"])),
        "censored_idea": cens_i,
        "censored_base": cens_b,
        "t90_evaluable": evaluable,
        "p": pvals,
        "p_improve_hu2": max(pvals["f_reduce"], pvals["t_tol"]),
        "p_improve_hu1": min(
            max(pvals["f_reduce"], pvals["t_tol"]),
            max(pvals["t_reduce"], pvals["f_noninf"]),
        ),
        "f_reduced_ci": bool(f_stats["ci_high"] < 0.0),
        "t90_over_15pct": bool(t_stats["mean"] > TOL_LOG_T90),
        # With the idea arm censored at T the difference is a LOWER bound, so a
        # violation is valid whenever the baseline arm is (almost) uncensored.
        "t90_slower": bool(
            t_stats["mean"] > TOL_LOG_T90 and (evaluable or cens_b <= MAX_CENSORED)
        ),
        "f_ok_dropped": bool(idea["f_ok"].mean() < base["f_ok"].mean() - 0.05),
    }


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (delegates to the E3 helper)."""
    return E3.holm(pvalues) if pvalues else []


def tuned_best_constant(tuning_dir: Path, tag: str) -> dict[tuple, float]:
    """``{(preset, alpha): beta}`` of the best constant beta found in tuning."""
    path = tuning_dir / f"hu1{tag}.json"
    if not path.exists():
        return {}
    out = {}
    for cell in json.loads(path.read_text())["cells"]:
        beta = float(re.search(r"beta([0-9.e-]+)$", cell["best_constant"]).group(1))
        out[(cell["preset"], cell["alpha"])] = beta
    return out


def set_of(config: dict, idea: str) -> str:
    """Label of the result set: main / lowbeta (exploratory) / explore."""
    if idea in ("hu2x", "hu2s"):
        return "explore"
    if config["train"]["horizon_c"] != 150:
        return "lowbeta"
    return "main"


def collect_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Pair every idea cell with its baseline(s) and compute the statistics."""
    index = index_by_hash([args.e3_root, args.root])
    best_main = tuned_best_constant(args.tuning, "")
    best_low = tuned_best_constant(args.tuning, "_lowbeta")
    rows: list[dict[str, Any]] = []
    for directory in sorted(args.root.glob("*__*")):
        if not (directory / "metrics.json").exists():
            continue
        run = load_run(directory)
        cfg = run["config"]
        idea = idea_of(cfg)
        if idea == "baseline":
            continue
        kind = set_of(cfg, idea)
        preset, alpha = cfg["env"]["preset"], cfg["rl"]["alpha"]
        if idea == "hu1":
            low = kind == "lowbeta"
            best = (best_low if low else best_main)[(preset, alpha)]
            betas = {"primary": best}
            if not low:
                betas.update({f"const_{b:g}": b for b in (0.05, 0.2, 0.4) if b != best})
        else:
            betas = {"primary": cfg["coupling"]["beta"]}
        for role, beta in betas.items():
            base_cfg = baseline_config(cfg, beta)
            digest = base_cfg.hash()[:8]
            if digest not in index:
                raise SystemExit(f"baseline not found (hash {digest}): {cfg}")
            row = paired_cell(run, load_run(index[digest]), args.n_boot)
            row.update(
                {
                    "idea": idea,
                    "set": kind,
                    "role": role,
                    "preset": preset,
                    "alpha": alpha,
                    "beta": beta if idea != "hu1" else None,
                    "beta_baseline": beta,
                    "beta0": cfg["coupling"]["beta"] if idea == "hu1" else None,
                    "tau_frac": cfg["coupling"]
                    .get("schedule_params", {})
                    .get("tau_frac"),
                    "eps": cfg["constraint"]["params"].get("eps"),
                    "theta": cfg["theta"],
                    "horizon_c": cfg["train"]["horizon_c"],
                    "config_dir": directory.name,
                    "baseline_dir": index[digest].parent.name
                    + "/"
                    + index[digest].name,
                }
            )
            rows.append(row)
    return rows


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """(set, idea, environment) level: intersection-union p and Holm."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        if row["role"] == "primary":
            groups.setdefault((row["set"], row["idea"], row["preset"]), []).append(row)
    out = []
    for (kind, idea, preset), cells in sorted(groups.items()):
        key = "p_improve_hu1" if idea == "hu1" else "p_improve_hu2"
        item = {
            "set": kind,
            "idea": idea,
            "preset": preset,
            "n_cells": len(cells),
            "p_improve": max(c[key] for c in cells),
            "p_f_reduce": max(c["p"]["f_reduce"] for c in cells),
            "p_t_reduce": max(c["p"]["t_reduce"] for c in cells),
            "any_headroom": any(c["f_lock_base"] >= HEADROOM for c in cells),
            "n_f_reduced_ci": sum(c["f_reduced_ci"] for c in cells),
            "n_t90_over_15pct": sum(c["t90_over_15pct"] for c in cells),
            "n_t90_slower": sum(c["t90_slower"] for c in cells),
            "n_f_ok_dropped": sum(c["f_ok_dropped"] for c in cells),
            "n_t90_unevaluable": sum(not c["t90_evaluable"] for c in cells),
        }
        out.append(item)
    families: dict[tuple, list[dict]] = {}
    for item in out:
        families.setdefault((item["set"], item["idea"]), []).append(item)
    for members in families.values():
        for item, adj in zip(members, holm([m["p_improve"] for m in members])):
            item["p_improve_holm_family"] = adj
            item["family_size"] = len(members)
    main = [i for i in out if i["set"] == "main"]
    for item, adj in zip(main, holm([m["p_improve"] for m in main])):
        item["p_improve_holm_main"] = adj
        item["family_size_main"] = len(main)
    return out


def verdicts(rows: list[dict], agg: list[dict]) -> dict[str, Any]:
    """Apply the pre-registered rejection rules per (set, idea)."""
    out: dict[str, Any] = {}
    for kind, idea in sorted({(a["set"], a["idea"]) for a in agg}):
        items = [a for a in agg if (a["set"], a["idea"]) == (kind, idea)]
        cells = [
            r
            for r in rows
            if r["role"] == "primary" and (r["set"], r["idea"]) == (kind, idea)
        ]
        improved = [i["preset"] for i in items if i["p_improve_holm_family"] < LEVEL]
        text: str
        if idea == "hu1":
            text = (
                "NOT REJECTED (Pareto improvement over best constant beta in: "
                + ", ".join(improved)
                + ")"
                if improved
                else "REJECTED (no Pareto improvement over the best constant beta)"
            )
        else:
            headroom = [c for c in cells if c["f_lock_base"] >= HEADROOM]
            slower = [c for c in cells if c["t90_slower"]]
            dropped = [c for c in cells if c["f_ok_dropped"]]
            reduced = [c for c in headroom if c["f_reduced_ci"]]
            reasons = [
                f"t90 > +15% in {len(slower)}/{len(cells)} cells",
                f"F_lock reduced (CI) in {len(reduced)}/{len(headroom)} cells "
                "with headroom",
                f"F_ok dropped by > 5 points in {len(dropped)}/{len(cells)} cells",
            ]
            ok = not slower and headroom and len(reduced) == len(headroom)
            ok = ok and bool(improved)
            text = ("NOT REJECTED" if ok else "REJECTED") + " (" + "; ".join(reasons)
            text += ")"
            if not headroom:
                text += "; baseline F_lock ~ 0 everywhere: F_lock cannot decrease"
        out[f"{kind}/{idea}"] = {
            "verdict": text,
            "improved_envs": improved,
            "n_cells": len(cells),
            "n_cells_with_headroom": sum(c["f_lock_base"] >= HEADROOM for c in cells),
        }
    return out


def fmt_ci(stat: dict, digits: int = 3) -> str:
    """Format ``mean [low, high]``."""
    return (
        f"{stat['mean']:+.{digits}f} [{stat['ci_low']:+.{digits}f}, "
        f"{stat['ci_high']:+.{digits}f}]"
    )


def render(rows: list[dict], agg: list[dict], verd: dict) -> str:
    """Markdown tables of the evaluation."""
    lines = ["# E4 Hu1/Hu2 evaluation (seed 0, CRN paired vs baseline)", ""]
    for key, value in verd.items():
        lines.append(f"- **{key}**: {value['verdict']}")
    lines.append("")
    for kind in ("main", "lowbeta", "explore"):
        part = [r for r in rows if r["set"] == kind]
        if not part:
            continue
        lines += [
            f"## set: {kind}",
            "",
            "| idea | role | env | alpha | beta | hp | F_lock idea / base "
            "| dF_lock [95% CI] | t90 idea / base | dlog t90 [95% CI] "
            "| F_ok / F_und idea | F_ok / F_und base | p_opt final idea / base "
            "| cens idea/base | p_F | p_t | p_improve |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in part:
            if r["idea"] == "hu1":
                hp = f"b0={r['beta0']:g}, tau={r['tau_frac']:g}T"
                beta = f"vs const {r['beta_baseline']:g}"
            else:
                hp = f"eps={r['eps']:g}, theta={r['theta']:g}"
                beta = f"{r['beta']:g}"
            key = "p_improve_hu1" if r["idea"] == "hu1" else "p_improve_hu2"
            lines.append(
                f"| {r['idea']} | {r['role']} | {r['preset']} | {r['alpha']:g} "
                f"| {beta} | {hp} | {r['f_lock_idea']:.3f} / {r['f_lock_base']:.3f} "
                f"| {fmt_ci(r['d_f_lock'], 4)} "
                f"| {r['t90_idea']:.0f} / {r['t90_base']:.0f} "
                f"| {fmt_ci(r['d_log_t90'])} "
                f"| {r['f_ok_idea']:.3f} / {r['f_undecided_idea']:.3f} "
                f"| {r['f_ok_base']:.3f} / {r['f_undecided_base']:.3f} "
                f"| {r['p_opt_final_idea']:.3f} / {r['p_opt_final_base']:.3f} "
                f"| {r['censored_idea']:.2f}/{r['censored_base']:.2f} "
                f"| {r['p']['f_reduce']:.3g} | {r['p']['t_reduce']:.3g} "
                f"| {r[key]:.3g} |"
            )
        lines.append("")
    lines += [
        "## (idea, environment) level, Holm",
        "",
        "| set | idea | env | cells | p_improve (IUT) | Holm (family) | family "
        "| Holm (main, all) | headroom |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for a in agg:
        lines.append(
            f"| {a['set']} | {a['idea']} | {a['preset']} | {a['n_cells']} "
            f"| {a['p_improve']:.3g} | {a['p_improve_holm_family']:.3g} "
            f"| {a['family_size']} | {a.get('p_improve_holm_main', float('nan')):.3g} "
            f"| {a['any_headroom']} |"
        )
    return "\n".join(lines) + "\n"


def render_tuning(tuning_dir: Path) -> str:
    """Markdown tables of the tuning results (tuning seeds only)."""
    lines = ["# E4 Hu1/Hu2 tuning (seeds >= 10000)", ""]
    for path in sorted(tuning_dir.glob("*.json")):
        data = json.loads(path.read_text())
        lines += [f"## {path.stem}", ""]
        for cell in data["cells"]:
            lines.append(
                f"### {cell['preset']}, alpha={cell['alpha']:g}, beta={cell['beta']}, "
                f"horizon_c={cell['horizon_c']:g}, theta={cell['theta']:g}"
            )
            lines += ["", "| config | F_lock | t90 | censored |", "|---|---|---|---|"]
            for group in ("baselines", "candidates"):
                for name, m in cell[group].items():
                    mark = " **(chosen)**" if name == cell["chosen"] else ""
                    mark += " (best const)" if name == cell["best_constant"] else ""
                    lines.append(
                        f"| {name}{mark} | {m['f_lock']:.4f} | {m['t90']:.0f} "
                        f"| {m['t90_censored']:.2f} |"
                    )
            lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Run the analysis and write the report files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results" / "e4_hu")
    parser.add_argument(
        "--e3-root", type=Path, default=ROOT / "results" / "e3_success_signal"
    )
    parser.add_argument(
        "--tuning", type=Path, default=ROOT / "results" / "e4_hu_tuning"
    )
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    rows = collect_rows(args)
    agg = aggregate(rows)
    verd = verdicts(rows, agg)
    meta = {
        "margin_f_lock": MARGIN_F,
        "tol_log_t90": TOL_LOG_T90,
        "effect_log_t90": EFFECT_LOG_T90,
        "max_censored": MAX_CENSORED,
        "note": "p-values are raw one-sided normal-approximation values; "
        "Holm across all five ideas x three environments is left to the "
        "merged analysis (use cells/aggregate p_improve of the main set).",
    }
    out = {"meta": meta, "cells": rows, "aggregate": agg, "verdicts": verd}
    (args.root / "analysis_hu.json").write_text(json.dumps(out, indent=2))
    text = render(rows, agg, verd)
    (args.root / "analysis_hu.md").write_text(text)
    (args.tuning / "tuning_tables.md").write_text(render_tuning(args.tuning))
    print(text)


if __name__ == "__main__":
    main()
