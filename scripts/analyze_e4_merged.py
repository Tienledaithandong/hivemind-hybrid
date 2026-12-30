"""Merged E4 analysis: Holm across ideas x environments (pre-registered family).

Inputs: ``results/e4_hu/analysis_hu.json`` and ``results/e4_ac/analysis_ac.json``
(raw one-sided p-values that the idea is an improvement under its own criterion).
For each (idea, environment) the p-value is the maximum over the evaluated
(alpha, beta) cells (intersection-union: the idea must improve in all of them).
Holm is then applied over the whole family: 4 ideas x 3 environments = 12 tests
(the optional Ac1+Ac2 combination was not run, so the planned 15 reduce to 12).
Writes ``results/e4_merged/analysis.{json,md}``.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path("results")
ENVS = ["near zero", "evenly spaced", "near one"]


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in the input order."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def collect() -> dict[tuple[str, str], float]:
    """Return {(idea, env): max raw p over cells}."""
    out: dict[tuple[str, str], float] = {}
    hu = json.loads((ROOT / "e4_hu/analysis_hu.json").read_text())
    for row in hu["aggregate"]:
        if row["set"] == "main":
            out[(row["idea"], row["preset"])] = float(row["p_improve"])
    ac = json.loads((ROOT / "e4_ac/analysis_ac.json").read_text())
    cells: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in ac["holm_ready"]:
        if row["comparator"] == "baseline" and row["idea"] in ("ac1", "ac2"):
            cells[(row["idea"], row["preset"])].append(float(row["p_raw"]))
    for key, values in cells.items():
        out[key] = max(values)
    return out


def main() -> None:
    """Compute merged Holm and write the report files."""
    raw = collect()
    keys = sorted(raw, key=lambda k: (k[0], ENVS.index(k[1])))
    adjusted = holm([raw[k] for k in keys])
    rows = [
        {"idea": k[0], "env": k[1], "p_raw": raw[k], "p_holm": p}
        for k, p in zip(keys, adjusted)
    ]
    out_dir = ROOT / "e4_merged"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "analysis.json").write_text(json.dumps(rows, indent=2))
    lines = ["| idea | env | p_raw | p_Holm (m=%d) | reject H0 at 0.05 |" % len(rows)]
    lines += ["|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['idea']} | {r['env']} | {r['p_raw']:.3g} | {r['p_holm']:.3g} | "
            f"{'yes' if r['p_holm'] < 0.05 else 'no'} |"
        )
    text = "\n".join(lines)
    (out_dir / "analysis.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
