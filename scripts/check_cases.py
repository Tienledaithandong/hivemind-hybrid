"""Replay the six exported trajectories directly in Python, without a web server."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import torch


def verify(folder, key):
    """Check both exported trajectories against the Python simulator."""
    from hivemind.simulator import SimulationSession, build_config

    metadata = json.loads((folder / f"{key}.json").read_text(encoding="utf-8"))
    file = folder / f"{key}.csv"
    assert hashlib.sha256(file.read_bytes()).hexdigest() == metadata["csv_sha256"]
    with file.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3002
    methods = {"baseline", "cl_only" if key == "A" else "ac1"}
    assert metadata["case"] == key and metadata["step_shown"] == 1500
    assert len(metadata["requests"]) == 2
    assert {r["algorithm"] for r in metadata["requests"]} == methods
    for request in metadata["requests"]:
        method = request["algorithm"]
        config = build_config(
            request["common"], method, request["params"], request["preset"]
        )
        run = SimulationSession(config)
        n, arms = config.population.size, config.env.n_action
        subset = [row for row in rows if row["algorithm"] == method]
        assert len(subset) == run.max_steps + 1
        for step, row in enumerate(subset):
            frame = run.forward() if step else run.frame
            assert frame.step == step == int(row["step"])
            assert (int(row["N"]), int(row["A"]), int(row["seed"])) == (
                n,
                arms,
                config.seed,
            )
            assert (
                row["preset"] == config.env.preset
                and json.loads(row["params"]) == request["params"]
            )
            assert (
                float(row["alpha"]) == config.rl.alpha
                and float(row["beta"]) == config.coupling.beta
            )
            assert (
                float(row["gap"]) == config.env.gap
                and float(row["theta"]) == config.theta
            )
            visits = [int(row[f"visits_{i + 1}"]) for i in range(arms)]
            probabilities = [float(row[f"policy_{i + 1}"]) for i in range(arms)]
            assert visits == frame.nest_counts and sum(visits) == (n if step else 0)
            assert (
                probabilities == frame.mean_policy
                and float(row["p_opt"]) == frame.p_opt
            )
            assert (
                (float(row["reward_mean"]) == frame.mean_reward)
                if step
                else (row["reward_mean"] == "")
            )
            assert row["first_update_above_90"] == (
                "" if frame.t90 is None else str(frame.t90)
            )
            for label, share in (
                ("ok", frame.f_ok),
                ("lock", frame.f_lock),
                ("undecided", frame.f_undec),
            ):
                assert int(row[label]) == round(n * share), (key, method, step, label)
        print(
            f"{key} {method} | {len(subset)} rows match | p_opt={frame.p_opt:.8f} "
            f"| ok={row['ok']} lock={row['lock']} undecided={row['undecided']} "
            f"| first >90%={frame.t90}"
        )


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run Python without -O so all checks are active.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "project",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[1],
        help="Project root containing src/hivemind",
    )
    parser.add_argument("--cases", type=Path, default=Path("replay/evidence/cases"))
    args = parser.parse_args()
    if not args.cases.is_dir():
        parser.error("Run scripts/capture_app.py first or specify --cases.")
    sys.path.insert(0, str(args.project.resolve() / "src"))
    torch.set_num_threads(1)
    for case in ("A", "B", "C"):
        verify(args.cases, case)
    print("Verified 9006 exported rows, including six initial states.")
