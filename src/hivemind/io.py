"""Persist every run under ``results/<exp_id>/<name>__<hash>/``."""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from hivemind.config import Config
from hivemind.runner import RunResult

_SUMMARY_COLUMNS = [
    "name",
    "hash",
    "alpha",
    "beta",
    "size",
    "runs",
    "steps",
    "f_lock",
    "f_lock_ci_low",
    "f_lock_ci_high",
    "f_ok",
    "f_undecided",
    "t90",
    "t90_censored",
    "regret_auc",
    "wall_seconds",
]


def _git_state() -> tuple[str, bool | None]:
    """Return ``(HEAD sha, dirty)``; outputs (results/, runs/) are ignored."""
    cwd = Path(__file__).parent

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True, cwd=cwd
        ).stdout.strip()

    try:
        top = Path(git("rev-parse", "--show-toplevel"))
        sha = git("rev-parse", "HEAD")
        changes = subprocess.run(
            ["git", "status", "--porcelain", "--", ":!results", ":!runs"],
            capture_output=True,
            text=True,
            check=True,
            cwd=top,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown", None
    return sha, bool(changes)


def collect_meta(device: str, wall_seconds: float) -> dict:
    """Reproducibility metadata: code version, libraries, hardware, time."""
    sha, dirty = _git_state()
    return {
        "git_sha": sha,
        "git_dirty": dirty,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "device": device,
        "wall_seconds": round(wall_seconds, 2),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


class ResultStore:
    """Reads and writes run directories below ``root``."""

    def __init__(self, root: Path) -> None:
        """Use ``root`` (created on demand) as the results directory."""
        self.root = Path(root)

    def run_dir(self, exp_id: str, name: str, config: Config) -> Path:
        """Directory of one configuration; the hash makes it collision-free."""
        return self.root / exp_id / f"{name}__{config.hash()[:8]}"

    @staticmethod
    def is_done(directory: Path) -> bool:
        """Return True once ``metrics.json`` exists (it is written last)."""
        return (directory / "metrics.json").exists()

    def save(
        self, directory: Path, name: str, config: Config, result: RunResult
    ) -> None:
        """Write config, metadata, metrics and arrays for one run."""
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "config.yaml", "w", encoding="utf-8") as handle:
            yaml.safe_dump(config.to_dict(), handle, sort_keys=False)
        meta = collect_meta(config.device, result.wall_seconds)
        (directory / "meta.json").write_text(json.dumps(meta, indent=2))
        np.savez_compressed(directory / "per_run.npz", **result.per_run)
        np.savez_compressed(directory / "curves.npz", **result.curves)
        metrics = {
            "name": name,
            "hash": config.hash(),
            "config": config.to_dict(),
            "summary": result.summary,
        }
        # Written last: its presence marks the run as complete.
        (directory / "metrics.json").write_text(json.dumps(metrics, indent=2))

    def load_metrics(self, directory: Path) -> dict:
        """Read ``metrics.json`` of a finished run."""
        return json.loads((directory / "metrics.json").read_text())

    def write_summary(self, exp_id: str) -> Path:
        """Collect all finished runs of ``exp_id`` into ``summary.csv``."""
        rows = []
        for directory in sorted((self.root / exp_id).glob("*__*")):
            if not self.is_done(directory):
                continue
            data = self.load_metrics(directory)
            meta = json.loads((directory / "meta.json").read_text())
            cfg, summ = data["config"], data["summary"]
            rows.append(
                {
                    "name": data["name"],
                    "hash": data["hash"][:8],
                    "alpha": cfg["rl"]["alpha"],
                    "beta": cfg["coupling"]["beta"],
                    "size": cfg["population"]["size"],
                    "runs": cfg["population"]["runs"],
                    "steps": int(summ["steps"]),
                    "f_lock": summ["f_lock"],
                    "f_lock_ci_low": summ["f_lock_ci_low"],
                    "f_lock_ci_high": summ["f_lock_ci_high"],
                    "f_ok": summ["f_ok"],
                    "f_undecided": summ["f_undecided"],
                    "t90": summ["t90"],
                    "t90_censored": summ["t90_censored"],
                    "regret_auc": summ["regret_auc"],
                    "wall_seconds": meta["wall_seconds"],
                }
            )
        path = self.root / exp_id / "summary.csv"
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=_SUMMARY_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        return path
