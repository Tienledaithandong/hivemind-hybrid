"""Check the simulation values typeset in the experimental chapter of report v2."""

import json
import re

import numpy as np


def check_printed(runs, reference, analysis):
    """Read the versioned LaTeX table cells and compare at their printed precision."""
    tex = reference.read("chapters/experiment.tex").decode()
    tables = [line.split("&") for line in tex.splitlines() if "&" in line]
    assert len(tables) == 78 and r"\Flock" in tables[11][1]
    rows = []
    values = {
        k: json.loads((v / "metrics.json").read_bytes())["summary"]
        for k, v in runs.items()
    }

    def emit(block, row, col, *numbers):
        cell = tables[row][col].replace(r"\,", "").replace("{,}", ".")
        cell = (
            cell.replace("{", "")
            .replace("}", "")
            .replace(r"\geq", ">=")
            .replace(r"\leq", "<=")
        )
        tokens = re.findall(r"(?:[<>]=)?-?\d+(?:\.\d+)?", cell)
        assert len(numbers) == len(tokens), (row, col, numbers, tokens)
        for printed, value in zip(tokens, numbers):
            operation = printed[:2] if "=" in printed else ""
            raw = printed[len(operation) :]
            new = str(value).strip()
            same_operator = new.startswith(operation) if operation else "=" not in new
            actual = float(new.replace(">=", "").replace("<=", ""))
            places = len(raw.partition(".")[2])
            unit = 10 ** (-places)
            delta = abs(actual - float(raw))
            match = same_operator and delta <= unit * 0.5 + 1e-11
            if float(raw) == 0 and places == 0:
                match = match and actual == 0
            rows.append(
                dict(
                    block=block,
                    row=row,
                    column=col,
                    report=printed,
                    rerun=new,
                    decimal_places=places,
                    match=match,
                )
            )

    cases = [
        ("pure_cl_a0.1", "f_lock"),
        ("pure_cl_a0.1", "f_ok"),
        ("a0.1_b0.1", "f_lock"),
        ("a0.1_b0.5", "f_lock"),
        ("a0.1_b0.9", "f_lock"),
        ("a0.1_b0.1", "f_ok"),
        ("pure_imitation_b0.5", "p_opt_final"),
        ("t90_a0.05_b0.05", "t90"),
        ("t90_a0.05_b0.5", "t90"),
    ]
    for i, (case, metric) in enumerate(cases, 11):
        folder = runs["e0_reproduce", case]
        with np.load(folder / "per_run.npz") as f:
            emit("E0", i, 2, np.mean(f[metric], dtype=np.float64))
    for i, g in enumerate((0.05, 0.1, 0.2), 21):
        for j, a in enumerate((0.02, 0.05, 0.1, 0.2), 1):
            emit("E1", i, j, 100 * values["e1_lockin", f"alpha{a}_gap{g}"]["f_lock"])

    base = analysis["e2d_small_beta/analysis.json"]["cells"]
    grid = sorted((c for c in base if c["new"]), key=lambda c: (c["alpha"], c["beta"]))
    assert len(grid) == 12
    for i, c in enumerate(grid, 25):
        emit("E2d", i, 3, 100 * c["f_lock"])
        emit("E2d", i, 4, 100 * c["f_undec"])
        emit("E2d", i, 5, c["beff"])
        emit("E2d", i, 6, *c["ci"].strip("[]").split(","))
    sens = analysis["e2d_sensitivity/analysis.md"]
    entries = [x.split("|")[3].strip() for x in sens if x.startswith("| 0.")]
    assert len(entries) == 20
    for i in range(3):
        for j, k in enumerate([0, 2, 1, 3, 4], 1):
            emit("E2d sensitivity", 38 + i, j, entries[4 * k + i])

    envs = ["near zero", "evenly spaced", "near one"]
    signal = "e3_success_signal"
    for i, env in enumerate(envs, 42):
        for j, rule in enumerate(("success", "neutral_matched", "anti"), 1):
            name = f"name{rule}_preset{env}_alpha0.1_beta0.2"
            emit("E3", i, j, values[signal, name]["t90"])
        emit("E3", i, 4, values[signal, name]["t90_censored"] * 100)
    study = analysis["e4_ac/analysis_ac.json"]
    ac1 = study["h4"]["baseline"]["rows"]

    def order(c):
        return (envs.index(c["preset"]), c["alpha"], c["beta"])

    for i, c in enumerate(sorted(ac1, key=order), 51):
        a, b, env = c["alpha"], c["beta"], c["preset"]
        key = f"namesuccess_preset{env}_alpha{a}_beta{b}"
        exp = f"ac1_{env.replace(' ', '_')}_a{a}_b{b}"
        emit("Ac1", i, 3, values[signal, key]["t90"])
        emit("Ac1", i, 4, values["e4_ac", exp]["t90"])
        t = c["t90"]
        emit("Ac1", i, 5, 100 * np.expm1(t["mean"]))
        emit("Ac1", i, 6, 100 * np.expm1(t["ci_low"]), 100 * np.expm1(t["ci_high"]))
    for i, c in enumerate(
        sorted(study["h5"]["ratio"], key=lambda c: (c["alpha"], c["beta"])), 64
    ):
        emit("Ac2", i, 2, c["ratio_cl"])
        emit("Ac2", i, 3, c["ratio_mcl"])
        emit("Ac2", i, 4, c["abs_gap_diff"], *c["abs_gap_ci"])
    for i, name in enumerate(("baseline", "ratematched", "ac1", "ac2"), 69):
        d = values["e4_ac", name + "_x_evenly_spaced_a0.1_b0.002"]
        for j, k in enumerate(("f_lock", "f_ok", "f_undecided", "t90_censored"), 1):
            emit("E4 low beta", i, j, 100 * d[k])
        emit("E4 low beta", i, 5, d["t90"])
    merged = analysis["e4_merged/analysis.json"]
    for i, method in enumerate(("ac1", "ac2", "hu1", "hu2"), 74):
        items = [c for c in merged if c["idea"] == method]
        emit("Holm", i, 1, sum(c["p_holm"] < 0.05 for c in items), len(items))
    return rows
