r"""Small end-to-end demo: baseline imitation vs two controls vs Fermi-EMA (Ac1).

Input  : a handful of CLI options (environment, alpha, beta, population size).
Output : a table printed to the terminal and, under ``results/demo/<time>/``,
         ``config.yaml``, ``summary.csv`` and ``p_opt_curve.png``.

Example (about a few minutes on CPU, R=50 runs x N=100 agents):
    OMP_NUM_THREADS=2 python scripts/demo.py --env "evenly spaced" \
        --alpha 0.1 --beta 0.05

The demo uses small R and N, so its numbers follow the direction of the E3/E4
results but do not match them digit for digit.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import yaml

from hivemind.config import Config
from hivemind.runner import run_config

ROOT = Path(__file__).resolve().parents[1]
SELECTED = ROOT / "results" / "e4_ac_tuning" / "selected.json"
DEFAULT_FERMI = {"eta": 0.2, "s": 30.0}  # corner of the tuning grid (see docs/04e3)


def fermi_params(env: str, alpha: float, beta: float) -> dict[str, float]:
    """Return tuned Ac1 parameters for the nearest tuned cell, else defaults."""
    if not SELECTED.exists():
        return dict(DEFAULT_FERMI)
    selected = json.loads(SELECTED.read_text())
    key = f"{env.replace(' ', '_')}_a{alpha:g}_b{beta:g}"
    if key in selected:
        return dict(selected[key]["ac1"]["params"])
    return dict(DEFAULT_FERMI)


def build_configs(args: argparse.Namespace) -> dict[str, Config]:
    """Build the four configurations compared in the demo."""
    base = {
        "env": {"name": "linear", "preset": args.env, "n_action": 10, "gap": 0.1},
        "population": {"runs": args.runs, "size": args.size},
        "rl": {"name": "cl", "alpha": args.alpha},
        "train": {"steps": None, "horizon_c": 150, "log_every": 100},
        "seed": args.seed,
        "device": "cpu",
    }

    def with_coupling(name: str, beta: float, params: dict | None = None) -> Config:
        coupling = {"name": name, "beta": beta, "partners": "complete"}
        if params:
            coupling["params"] = params
        return Config.from_dict({**base, "coupling": coupling})

    return {
        "no_coupling (beta=0)": with_coupling("none", 0.0),
        "success (baseline)": with_coupling("success", args.beta),
        "neutral_matched": with_coupling("neutral_matched", args.beta),
        "fermi_ema (Ac1)": with_coupling(
            "fermi_ema", args.beta, fermi_params(args.env, args.alpha, args.beta)
        ),
    }


def main() -> None:
    """Run the demo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", default="evenly spaced")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "demo")
    args = parser.parse_args()

    configs = build_configs(args)
    out_dir = args.out / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(
        yaml.safe_dump({k: c.to_dict() for k, c in configs.items()}, sort_keys=False)
    )

    rows, curves = [], {}
    for name, config in configs.items():
        result = run_config(config)
        s = result.summary
        rows.append(
            {
                "rule": name,
                "f_lock": round(s["f_lock"], 4),
                "f_ok": round(s["f_ok"], 4),
                "t90": round(s["t90"], 1),
                "t90_censored": round(s["t90_censored"], 3),
                "seconds": round(result.wall_seconds, 1),
            }
        )
        curves[name] = (result.curves["step"], result.curves["p_opt"].mean(axis=0))
        print(rows[-1], flush=True)

    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, (steps, p_opt) in curves.items():
        ax.plot(steps, p_opt, label=name)
    ax.axhline(0.9, color="grey", ls=":", lw=0.8)
    ax.set_xlabel("step t")
    ax.set_ylabel("mean probability of the best arm")
    ax.set_title(f"{args.env}, alpha={args.alpha:g}, beta={args.beta:g}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "p_opt_curve.png", dpi=150)

    print(f"\nResults written to {out_dir}")
    width = max(len(r["rule"]) for r in rows)
    print(f"{'rule':<{width}}  F_lock   F_ok    t90  censored")
    for r in rows:
        print(
            f"{r['rule']:<{width}}  {r['f_lock']:<7} {r['f_ok']:<7} "
            f"{r['t90']:<6} {r['t90_censored']}"
        )


if __name__ == "__main__":
    main()
