"""Rebuild the E1–E4 analyses and compare them with the one-column report."""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import yaml
from printed import check_printed

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "scripts"
# The report specifies 5,000 bootstrap samples for E2 interpolation
# and 2,000 for the separate E2d sensitivity analysis.
JOBS = [
    ("e1", (), "e1_lockin/analysis.json"),
    ("e2", ("--n-boot", "5000"), "e2b_coupled_grid/analysis.json"),
    (
        "e2",
        ("--metric", "t90", "--n-boot", "5000"),
        "e2b_coupled_grid/analysis_t90.json",
    ),
    ("e2d", (), "e2d_small_beta/analysis.json"),
    ("e2d", ("--sensitivity", "--n-boot", "2000"), "e2d_sensitivity/analysis.md"),
    ("e3", (), "e3_success_signal/analysis.json"),
    ("e3", ("--root", "results/e3b_low_beta"), "e3b_low_beta/analysis.json"),
    ("e3", ("--root", "results/e3c_long_horizon"), "e3c_long_horizon/analysis.json"),
    ("e4_ac", (), "e4_ac/analysis_ac.json"),
    (
        "e4_hu",
        (
            "--root",
            "results/e4_hu",
            "--e3-root",
            "results/e3_success_signal",
            "--tuning",
            "results/e4_hu_tuning",
        ),
        "e4_hu/analysis_hu.json",
    ),
    ("e4_merged", (), "e4_merged/analysis.json"),
]


def read_csv(source, name):
    """Load one report table from the archive."""
    return list(
        csv.DictReader(io.StringIO(source.read("data/" + name + ".csv").decode("utf8")))
    )


def prepare(root, results, reference, mode):
    """Stage only the required numeric inputs in an isolated results tree."""
    runs = {}
    for row in read_csv(reference, "summary"):
        key = row["exp"] + "/" + row["name"] + "__" + row["hash"]
        folder = root / "results" / key
        folder.mkdir(parents=True)
        for name in ["metrics.json", "per_run.npz"]:
            (folder / name).write_bytes(results.read(f"{mode}/{key}/{name}"))
        meta = json.loads((folder / "metrics.json").read_bytes())
        (folder / "config.yaml").write_text(
            yaml.safe_dump(meta["config"], sort_keys=False), "utf8"
        )
        runs[(row["exp"], row["name"])] = folder
    assert len(runs) == 358
    for name in reference.namelist():
        if name.startswith("tuning/"):
            target = root / "results" / "e4_hu_tuning" / Path(name).name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(reference.read(name))
    return runs


def differences(old, new, key=""):
    """Yield divergent fields with enough context to locate any difference."""
    if isinstance(old, dict) and isinstance(new, dict):
        for k in sorted(set(old) | set(new)):
            if k not in old or k not in new:
                yield (key + "/" + k, "missing key")
            else:
                yield from differences(old[k], new[k], key + "/" + k)
    elif isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            yield (key, "length", len(old), len(new))
        for i, (a, b) in enumerate(zip(old, new)):
            yield from differences(a, b, key + "/" + str(i))
    elif old != new:
        yield (key, old, new)


def analyze(root, reference):
    """Run the unmodified analysis scripts on the fresh per-run arrays."""
    environment = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=str(HERE.parent / "src"))
    outputs = {}
    detailed = []
    for script, args, file in JOBS:
        command = [sys.executable, str(SCRIPTS / f"analyze_{script}.py"), *args]
        proc = subprocess.run(
            command,
            cwd=root,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf8",
        )
        if proc.returncode:
            raise RuntimeError(f"{file}\n{proc.stderr[-1800:]}")
        data = (root / "results" / file).read_text("utf8")
        comparison = reference.read("data/analysis/" + file.replace("/", "_")).decode(
            "utf8"
        )
        if file.endswith(".json"):
            a, b = json.loads(comparison), json.loads(data)
        else:
            a, b = (
                comparison.replace("\r", "").splitlines(),
                data.replace("\r", "").splitlines(),
            )
        outputs[file] = b
        diff = list(differences(a, b))
        for field, before, *rest in diff:
            after = rest[0] if rest else None
            delta = (
                abs(before - after)
                if isinstance(before, (int, float)) and isinstance(after, (int, float))
                else None
            )
            detailed.append(
                dict(file=file, field=field, report=before, new=after, delta=delta)
            )
        print(file, len(diff), "differences", flush=True)
    return outputs, detailed


def check_csv(runs, reference, outputs, z, mode):
    """Check the figure data at their stored precision and paired statistics."""
    tables = {}
    details = []
    lookup = {}
    for (group, case), folder in runs.items():
        record = json.loads((folder / "metrics.json").read_bytes())
        lookup[group, case] = record["summary"]

    def check(name, rows, *, keys=None):
        expected = read_csv(reference, name)
        rows = list(rows)
        assert len(rows) == len(expected), (name, len(rows), len(expected))
        if keys:

            def index(x):
                return tuple(str(x[k]) for k in keys)

            expected.sort(key=index)
            rows.sort(key=index)
        start = len(details)
        for i, (a, b) in enumerate(zip(expected, rows), 2):
            assert set(a) == set(b), (name, a, b)
            for k in a:
                if str(b[k]) == a[k]:
                    continue
                try:
                    delta = abs(float(b[k]) - float(a[k]))
                except (TypeError, ValueError):
                    delta = None
                if delta != 0:
                    details.append(
                        dict(
                            file=name + ".csv",
                            row=i,
                            field=k,
                            report=a[k],
                            new=b[k],
                            delta=delta,
                        )
                    )
        tables[name] = {"rows": len(rows), "differences": len(details) - start}

    small = []
    for a in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
        data = (
            lookup["e1b_small_alpha", f"a{a}_tau150"]
            if a < 0.02
            else lookup["e1_lockin", f"alpha{a}_gap0.1"]
        )
        small.append(
            dict(
                alpha=a,
                f_lock=round(data["f_lock"], 5),
                lo=round(data["f_lock_ci_low"], 5),
                hi=round(data["f_lock_ci_high"], 5),
                undec=round(data["f_undecided"], 5),
            )
        )
    check("e1_alpha", small)
    calib = []
    for b in (1, 2, 4, 8, 16, 32, 64, 128, 200, 256):
        row = {"B": b}
        for a, column in ((0.02, "a002"), (0.05, "a005"), (0.1, "a01"), (0.2, "a02")):
            row[column] = round(
                lookup["e2a_pcl_calibration", f"a{a}_B{b}"]["f_lock"], 5
            )
        calib.append(row)
    check("e2a_calib", calib)
    cells = outputs["e2d_small_beta/analysis.json"]["cells"]
    check("beff", cells)
    valid = [c for c in cells if c["kind"] == "interp" and c["beta"] > 0]
    check(
        "e2d_beff",
        (
            dict(
                alpha=c["alpha"],
                beta=c["beta"],
                ratio=round(c["ratio"], 6),
                beff=c["beff"],
                ci=c["ci"],
            )
            for c in valid
        ),
    )
    for a, name in ((0.05, "e2d_a005"), (0.1, "e2d_a01"), (0.2, "e2d_a02")):
        check(
            name,
            (
                dict(ratio=round(c["ratio"], 6), beffm1=round(float(c["beff"]) - 1, 6))
                for c in valid
                if c["alpha"] == a
            ),
        )

    e3, e4 = [], []
    for env in ("near zero", "evenly spaced", "near one"):

        def tt(method, preset=env):
            key = f"name{method}_preset{preset}_alpha0.1_beta0.2"
            return round(lookup["e3_success_signal", key]["t90"], 1)

        def aa(method, preset=env):
            key = f"{method}_{preset.replace(' ', '_')}_a0.1_b0.2"
            return round(lookup["e4_ac", key]["t90"], 1)

        e3.append(
            dict(
                env=env,
                success=tt("success"),
                neutral=tt("neutral_matched"),
                anti=tt("anti"),
            )
        )
        e4.append(dict(env=env, baseline=tt("success"), ac1=aa("ac1"), ac2=aa("ac2")))
    check("e3_t90", e3)
    check("e4_t90", e4)
    demo = {}
    for (exp, name), folder in runs.items():
        if exp != "demo":
            continue
        key = f"{mode}/demo/{folder.name}/curves.npz"
        with np.load(io.BytesIO(z.read(key))) as c:
            demo["step"] = c["step"][::10].tolist()
            demo["cl" if "pure" in name else "cl_imitation"] = [
                round(float(x), 4)
                for x in c["p_opt"].mean(axis=0, dtype=np.float64)[::10]
            ]
    check("demo_curve", (dict(zip(demo, row)) for row in zip(*demo.values())))

    crossings = []
    for (exp, case), folder in runs.items():
        if exp not in ("e3_success_signal", "e4_ac") or "evenly" not in case:
            continue
        meta = json.loads((folder / "metrics.json").read_bytes())
        cfg = meta["config"]
        method = case.split("_")[0].replace("namesuccess", "baseline")
        a, b = cfg["rl"]["alpha"], cfg["coupling"]["beta"]
        if (
            a != 0.1
            or b not in (0.002, 0.2)
            or method not in ("baseline", "ac1", "ac2")
        ):
            continue
        with np.load(folder / "per_run.npz") as data:
            for i, (t, c) in enumerate(zip(data["t90"], data["t90_censored"])):
                crossings.append(
                    dict(
                        method=method,
                        beta=b,
                        run=i,
                        t90=int(t),
                        censored=int(c),
                        hash=meta["hash"][:8],
                    )
                )
    check("crossings", crossings, keys=("hash", "run"))
    signal = outputs["e3_success_signal/analysis.json"]
    study = outputs["e4_ac/analysis_ac.json"]
    paired = []
    controls = []
    for method, ref, candidates in [
        ("success", "neutral_matched", signal["rows"]),
        ("ac1", "success", study["h4"]["baseline"]["rows"]),
        ("ac2", "success", study["h5"]["per_env"]),
        ("ac1", "neutral_matched", study["h4"]["neutral_matched"]["rows"]),
        ("ac1", "ratematched", study["h4"]["ratematched"]["rows"]),
    ]:
        for v in candidates:
            if method == "success" and v["comparator"] != ref:
                continue
            q = v["log_t90" if method == "success" else "t90"]
            item = dict(
                method=method,
                reference=ref,
                env=v["preset"],
                alpha=v["alpha"],
                beta=v["beta"],
                log_delta=q["mean"],
                pct=float(100 * np.expm1(q["mean"])),
                lo=float(100 * np.expm1(q["ci_low"])),
                hi=float(100 * np.expm1(q["ci_high"])),
            )
            if ref == "success" or method == "success":
                paired.append(item)
            else:
                controls.append(dict(item, p_holm=v["p_improve20_holm"]))
    keys = ("method", "reference", "env", "alpha", "beta")
    check("paired", paired, keys=keys)
    check("controls", controls, keys=keys)
    return tables, details


def write_audit(tables, diff_csv, diff_analysis, printed):
    """Keep exact differences, including rounding effects."""
    assert len(printed) == 216
    with (HERE / "printed.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(printed[0]))
        writer.writeheader()
        writer.writerows(printed)
    bad_printed = [row for row in printed if not row["match"]]
    print("Printed values:", len(printed), "inconsistent rounding:", len(bad_printed))
    status = {
        "printed_values": len(printed),
        "printed_differences": bad_printed,
        "tables": tables,
        "csv_rows": sum(t["rows"] for t in tables.values()),
        "csv_differences": diff_csv,
        "analysis_count": len(JOBS),
        "analysis_differences": diff_analysis,
    }
    assert len(tables) == 13 and status["csv_rows"] == 1370
    for label, items in [("Report table", diff_csv), ("Analysis", diff_analysis)]:
        peak = max((v["delta"] for v in items if v["delta"] is not None), default=0)
        print(label, "differences:", len(items), "max numeric difference:", peak)
    print("Additional report tables:", len(tables), "rows:", status["csv_rows"])
    (HERE / "report_audit.json").write_text(
        json.dumps(status, indent=2, ensure_ascii=False, allow_nan=False), "utf8"
    )
    if bad_printed or any(
        v["delta"] is None or v["delta"] > 1e-10 for v in diff_analysis + diff_csv
    ):
        sys.exit("Check differences in verification/report_audit.json.")


def main():
    """Run the complete audit using a temporary analysis workspace."""
    if not __debug__:
        raise SystemExit("Run without -O")
    with (
        ZipFile(HERE / "evidence.zip") as z,
        ZipFile(HERE / "report_tables.zip") as ref,
        tempfile.TemporaryDirectory() as tmp,
    ):
        root = Path(tmp)
        assert ref.read("data/summary.csv").replace(b"\r", b"") == z.read(
            "report.csv"
        ).replace(b"\r", b"")
        runs = prepare(root, z, ref, "rerun")
        outputs, diff = analyze(root, ref)
        tables, detail = check_csv(runs, ref, outputs, z, "rerun")
        printed = check_printed(runs, ref, outputs)
        write_audit(tables, detail, diff, printed)


if __name__ == "__main__":
    main()
