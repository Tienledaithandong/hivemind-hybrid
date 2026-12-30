"""Cross-check GitHub Pages simulations against the PyTorch implementation."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from web import ALGORITHMS, DEFAULTS, run_simulation

WORKER = Path(__file__).resolve().parents[1] / "studio" / "browser-worker.js"


@pytest.mark.skipif(
    not shutil.which("node"), reason="Node.js is needed to run the web worker"
)
@pytest.mark.parametrize("algorithm", list(ALGORITHMS))
@pytest.mark.parametrize(
    "overrides,preset",
    [
        ({}, "evenly spaced"),
        (
            {"n_bees": 23, "n_nests": 6, "seed": 42, "max_steps": 180, "beta": 0.2},
            "near one",
        ),
        (
            {
                "n_bees": 200,
                "n_nests": 12,
                "seed": 999999,
                "max_steps": 100,
                "gap": 0.05,
            },
            "near zero",
        ),
    ],
)
def test_browser_worker(algorithm, overrides, preset):
    payload = {
        "algorithm": algorithm,
        "common": {**DEFAULTS, **overrides},
        "preset": preset,
    }
    script = (
        "const run=require(process.argv[1]);"
        "console.log(JSON.stringify(run(JSON.parse(process.argv[2]))));"
    )
    data = json.loads(
        subprocess.check_output(
            ["node", "-e", script, str(WORKER), json.dumps(payload)]
        )
    )
    ref = run_simulation(payload)
    assert data["t90"] == ref["t90"]
    assert len(data["frames"]) == len(ref["frames"])
    for step, (a, b) in enumerate(zip(data["frames"], ref["frames"])):
        assert a[6] == b[6], step
        assert a[1:3] == b[1:3] and a[4] == b[4], step

    def series(run):
        return [[f[0], f[3], *f[5]] for f in run["frames"]]

    np.testing.assert_allclose(series(data), series(ref), atol=5e-7, rtol=0)
