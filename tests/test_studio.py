"""Check that what is drawn in the browser matches the experimental runner."""

import json

import numpy as np
import pytest
from web import DEFAULTS, encode, run_simulation

from hivemind.runner import run_config
from hivemind.simulator import ALGORITHMS, build_config


@pytest.mark.parametrize("method", list(ALGORITHMS))
@pytest.mark.filterwarnings("ignore:std\\(\\).*degrees of freedom.*:UserWarning")
def test_studio_matches_experiment(method):
    common = {**DEFAULTS, "max_steps": 80, "n_bees": 25, "n_nests": 4, "seed": 7}
    actual = json.loads(encode(run_simulation({"common": common, "algorithm": method})))
    expected = run_config(build_config(common, method))
    frames = actual["frames"]
    assert len(frames) == 81
    assert frames[0][6] == "@" * 25
    for _, ok, lock, _, visits, policy, arms in frames[1:]:
        assert len(arms) == 25 and sum(visits) == 25
        assert 0 <= ok + lock <= 25
        assert sum(policy) == pytest.approx(1.0, abs=1e-5)
        assert visits == [arms.count(c) for c in "ABCD"]
    for name, idx in [("p_opt", 0), ("reward", 3)]:
        np.testing.assert_array_equal(
            [f[idx] for f in frames[1:]], expected.curves[name][0]
        )
    end = expected.per_run
    assert frames[-1][1] == round(end["f_ok"][0] * 25)
    assert frames[-1][2] == round(end["f_lock"][0] * 25)
    assert actual["t90"] == (None if end["t90_censored"][0] else int(end["t90"][0]) + 1)


@pytest.mark.parametrize(
    "common",
    [
        {"n_bees": 201},
        {"max_steps": 3001},
        {"n_nests": 1},
        {"seed": -1},
        {"alpha": 0.9, "beta": 0.2},
        {"gap": 0.2},
    ],
)
def test_studio_rejects_out_of_bounds(common):
    with pytest.raises(ValueError):
        run_simulation({"common": common})
