"""Run every configuration of an experiment file.

Example:
    python scripts/run.py configs/experiments/e0_reproduce.yaml
Finished runs (same config hash) are skipped, so an interrupted Colab session
can simply be restarted; use --force to recompute.

"""

from __future__ import annotations

import argparse
import copy
import logging
from dataclasses import replace
from pathlib import Path

import torch

from hivemind.experiments import load_experiment
from hivemind.io import ResultStore
from hivemind.runner import run_config
from hivemind.tracking import NullLogger, TensorBoardLogger

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path, help="experiment YAML")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--device", default="auto", help="cpu, cuda or auto")
    parser.add_argument("--force", action="store_true", help="recompute finished")
    parser.add_argument("--only", nargs="*", help="run only these config names")
    parser.add_argument("--no-tensorboard", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run the experiment."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    experiment = load_experiment(args.experiment)
    store = ResultStore(args.results)
    print(f"[{experiment.exp_id}] {len(experiment.runs)} configs on {device}")

    for item in experiment.runs:
        if args.only and item.name not in args.only:
            continue
        config = replace(copy.deepcopy(item.config), device=device)
        directory = store.run_dir(experiment.exp_id, item.name, config)
        if store.is_done(directory) and not args.force:
            print(f"  skip  {item.name} (done)")
            continue
        logger = (
            NullLogger()
            if args.no_tensorboard
            else TensorBoardLogger(
                args.runs_dir / experiment.exp_id / f"{item.name}__{config.hash()[:8]}"
            )
        )
        result = run_config(config, logger)
        store.save(directory, item.name, config, result)
        s = result.summary
        print(
            f"  done  {item.name:<24} f_lock={s['f_lock']:.3f} "
            f"f_ok={s['f_ok']:.3f} t90={s['t90']:.0f} "
            f"({result.wall_seconds:.0f}s)"
        )
    print("summary:", store.write_summary(experiment.exp_id))


if __name__ == "__main__":
    main()
