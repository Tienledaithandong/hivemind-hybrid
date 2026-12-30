"""Recalculate the report table and compare independent reruns to archived arrays."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
KEYS = [
    "f_ok",
    "f_lock",
    "f_undecided",
    "t90",
    "t90_censored",
    "regret_auc",
    "p_opt_final",
]
BOUNDS = ["f_lock_ci_low", "f_lock_ci_high"]
REPORT_FIELDS = KEYS + BOUNDS


def means(a):
    """Compute report aggregates in float64."""
    return {key: float(np.mean(a[key], dtype=np.float64)) for key in KEYS}


def verify_arrays(a, b):
    """Return maximum absolute errors by field across matching arrays."""
    assert set(a) == set(b), (list(a), list(b))
    diffs = {}
    for key in a:
        assert a[key].shape == b[key].shape
        assert np.isfinite(b[key]).all(), key
        diffs[key] = float(np.abs(a[key].astype(float) - b[key].astype(float)).max())
    return diffs


def compare(z, fresh=None, *, pending=None):
    """Compare archived data with a new run or the bundled replay."""
    data = []
    manifest = json.loads(z.read("manifest.json"))
    summary = list(csv.DictReader(io.StringIO(z.read("report.csv").decode("utf8"))))

    if "first_wave.json" in z.namelist():
        first = set(json.loads(z.read("first_wave.json")))
        expected = 358
    else:
        first = set(manifest)
        expected = 71
    assert len(manifest) == len(set(manifest)) == expected
    assert len(first) == 71 and first.issubset(manifest)
    assert not (pending and fresh)
    listed = set(manifest)
    assert len(summary) == 358

    def arr(key):
        with np.load(io.BytesIO(z.read(key)), allow_pickle=False) as npz:
            return dict(npz)

    for row in summary:
        code = row["hash"]
        exp = row["exp"]
        name = row["name"]
        key = f"{exp}/{name}__{code}"
        reference = "original/" + key + "/"
        rr = arr(reference + "per_run.npz")
        metrics = json.loads(z.read(reference + "metrics.json"))
        cfg = metrics["config"]
        assert metrics["hash"].startswith(code) and cfg["seed"] == 0
        runs = int(row["runs"])
        steps = int(row["steps"])
        assert runs == cfg["population"]["runs"]
        assert int(row["size"]) == cfg["population"]["size"]
        assert float(row["alpha"]) == cfg["rl"]["alpha"]
        assert float(row["beta"]) == cfg["coupling"]["beta"]
        assert len(rr["t90"]) == runs
        assert all(np.isfinite(a).all() for a in rr.values())
        assert np.max(np.abs(rr["f_lock"] + rr["f_ok"] + rr["f_undecided"] - 1)) < 1e-6
        assert np.array_equal(rr["t90"] == steps, rr["t90_censored"])
        assert np.min(rr["min_policy"]) >= 0 and np.max(rr["simplex_error"]) < 1e-5
        vals = means(rr)
        vals.update({k: metrics["summary"][k] for k in BOUNDS})
        assert metrics["summary"]["steps"] == steps
        # p_opt_final is recorded separately, not in metrics.json.
        original_diff = max(abs(val - float(row[k])) for k, val in vals.items())
        metrics_diff = max(
            abs(val - float(metrics["summary"][k]))
            for k, val in vals.items()
            if k != "p_opt_final"
        )
        d = dict(
            exp=exp,
            name=name,
            hash=code,
            runs=runs,
            steps=steps,
            n=int(row["size"]),
            alpha=float(row["alpha"]),
            beta=float(row["beta"]),
            preset=cfg["env"]["preset"],
            gap=cfg["env"]["gap"],
            theta=cfg["theta"],
            wave=1 if key in first else 2,
            original=vals,
            report_delta=max(original_diff, metrics_diff),
        )
        supplemental = (
            pending and key not in listed and (pending / key / "metrics.json").is_file()
        )
        if key in listed or supplemental:
            if fresh or supplemental:
                base = (fresh or pending) / key
                rr2 = dict(np.load(base / "per_run.npz", allow_pickle=False))
                fresh_metrics = json.loads((base / "metrics.json").read_text("utf8"))
            else:
                rr2 = arr("rerun/" + key + "/per_run.npz")
                fresh_metrics = json.loads(z.read("rerun/" + key + "/metrics.json"))
            assert metrics["hash"] == fresh_metrics["hash"]
            diffs = verify_arrays(rr, rr2)
            d["replay"] = means(rr2)
            old_summary, new_summary = metrics["summary"], fresh_metrics["summary"]
            assert old_summary.keys() == new_summary.keys()
            assert all(np.isfinite(v) for v in new_summary.values())
            d["replay"].update({k: new_summary[k] for k in BOUNDS})
            summary_errors = {
                k: abs(new_summary[k] - old_summary[k])
                for k in old_summary
                if new_summary[k] != old_summary[k]
            }
            d["summary_delta"] = max(summary_errors.values(), default=0.0)
            d["report_errors"] = {
                k: abs(d["replay"][k] - float(row[k]))
                for k in REPORT_FIELDS
                if d["replay"][k] != float(row[k])
            }
            d["replay_report_delta"] = max(d["report_errors"].values(), default=0.0)
            d["delta"] = max(diffs.values())
            d["errors"] = {k: v for k, v in diffs.items() if v}
            d["summary_errors"] = summary_errors
            if reference + "curves.npz" in z.namelist():
                ref_curve = arr(reference + "curves.npz")
                new_curve = (
                    dict(np.load(base / "curves.npz", allow_pickle=False))
                    if fresh
                    else arr("rerun/" + key + "/curves.npz")
                )
                d["curve_delta"] = max(verify_arrays(ref_curve, new_curve).values())
                # The stride-3 samples end at step 1498. Read the true last point
                # separately so the chart agrees with per_run.npz at step 1500.
                x = new_curve["step"].tolist()
                y = new_curve["p_opt"].mean(axis=0, dtype=np.float64).tolist()
                if x[-1] < steps:
                    x.append(steps)
                    y.append(d["replay"]["p_opt_final"])
                d["trend"] = {"steps": x, "p": y}
            d["match"] = (
                max(
                    d["delta"],
                    d["report_delta"],
                    d["summary_delta"],
                    d["replay_report_delta"],
                    d.get("curve_delta", 0),
                )
                == 0
            )
        data.append(d)
    assert len({(r["exp"], r["name"], r["hash"]) for r in data}) == 358
    assert len({r["hash"] for r in data}) == 350
    assert sum("replay" in r for r in data) >= len(manifest)
    return data


def publish(data):
    """Export the CSV audit trail and dashboard data."""
    with (HERE / "comparison.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "exp",
                "name",
                "hash",
                "runs",
                "steps",
                "n",
                "alpha",
                "beta",
                "preset",
                "gap",
                "theta",
                "report_delta",
                "rerun",
                "max_delta",
                "curve_delta",
                "wave",
                "summary_delta",
                "replay_report_delta",
                "exact_match",
            ]
            + [f"{k}_{s}" for k in REPORT_FIELDS for s in ("archived", "rerun")]
        )
        for r in data:
            writer.writerow(
                [
                    r[k]
                    for k in (
                        "exp",
                        "name",
                        "hash",
                        "runs",
                        "steps",
                        "n",
                        "alpha",
                        "beta",
                        "preset",
                        "gap",
                        "theta",
                    )
                ]
                + [
                    r["report_delta"],
                    "replay" in r,
                    r.get("delta", ""),
                    r.get("curve_delta", ""),
                    r["wave"],
                    r.get("summary_delta", ""),
                    r.get("replay_report_delta", ""),
                    r.get("match", ""),
                ]
                + [
                    r.get(s, {}).get(k, "")
                    for k in REPORT_FIELDS
                    for s in ("original", "replay")
                ]
            )
    target = HERE.parent / "studio" / "results.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
        "utf8",
    )
    temp.replace(target)


def main():
    """Perform the requested verification and report mismatches."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--publish", action="store_true")
    parser.add_argument(
        "--rerun",
        type=Path,
        help="Fresh output folder for an optional independent CPU run.",
    )
    args = parser.parse_args()
    if not __debug__:
        sys.exit("Do not run verification with Python optimization enabled.")
    with ZipFile(HERE / "evidence.zip") as z:
        if args.rerun:
            import torch

            sys.path.insert(0, str(HERE.parent / "src"))
            from hivemind.config import Config
            from hivemind.io import ResultStore
            from hivemind.runner import run_config

            torch.set_num_threads(2)
            store = ResultStore(args.rerun)
            for key in json.loads(z.read("manifest.json")):
                exp, case = key.split("/")
                metrics = json.loads(z.read("original/" + key + "/metrics.json"))
                cfg = Config.from_dict(metrics["config"])
                assert cfg.device == "cpu" and cfg.hash() == metrics["hash"]
                path = store.run_dir(exp, metrics["name"], cfg)
                if not store.is_done(path):
                    print("Running", key, flush=True)
                    store.save(path, metrics["name"], cfg, run_config(cfg))
            for exp in {k.split("/")[0] for k in json.loads(z.read("manifest.json"))}:
                store.write_summary(exp)
        data = compare(z, args.rerun)
    r = [a for a in data if "replay" in a]
    print(
        "Archive rows, max abs. error:", len(data), max(d["report_delta"] for d in data)
    )
    print(
        "Recomputed cases, runs, matching, exactly equal:",
        len(r),
        sum(a["runs"] for a in r),
        sum(a["match"] for a in r),
        sum(a["delta"] == 0 for a in r),
    )
    print("Distinct config IDs:", len({d["hash"] for d in r}))
    print("Max error vs report incl. CI:", max(d["replay_report_delta"] for d in r))
    print("Max error across all summary fields:", max(d["summary_delta"] for d in r))
    print("Cases by group", Counter(a["exp"] for a in r))
    print(
        "Curve checks", [(a["name"], a["curve_delta"]) for a in r if "curve_delta" in a]
    )
    print("Differences", [(a["name"], a["errors"]) for a in r if a["delta"] > 0][:12])
    if args.publish:
        publish(data)
    if not all(a["match"] for a in r) or any(d["report_delta"] != 0 for d in data):
        sys.exit(1)


if __name__ == "__main__":
    main()
