import pytest

from hivemind.factory import build_population
from hivemind.sim_service import SimulationService
from hivemind.simulator import (
    ALGORITHMS,
    IDLE_ARM,
    SimulationSession,
    build_config,
    describe,
)

COMMON = {"n_bees": 30, "n_nests": 6, "alpha": 0.1, "beta": 0.05, "max_steps": 40}


def session(algorithm="baseline", **overrides):
    return SimulationSession(build_config({**COMMON, **overrides}, algorithm))


def test_every_algorithm_builds_and_steps():
    for key, algo in ALGORITHMS.items():
        params = {s.key: s.default for s in algo.params}
        sim = SimulationSession(build_config(COMMON, key, params))
        for _ in range(5):
            frame = sim.forward()
        assert frame.step == 5
        assert len(frame.arms) == COMMON["n_bees"]
        assert sum(frame.nest_counts) == COMMON["n_bees"]
        assert abs(sum(frame.mean_policy) - 1.0) < 1e-4


def test_step_zero_has_idle_bees():
    frame = session().frame
    assert frame.step == 0
    assert set(frame.arms) == {IDLE_ARM}
    assert frame.p_opt == pytest.approx(1 / COMMON["n_nests"])


def test_back_then_forward_replays_identical_frames():
    sim = session()
    frames = [sim.forward() for _ in range(10)]
    assert sim.back() == frames[8]
    assert sim.back() == frames[7]
    assert sim.forward() == frames[8]
    assert sim.forward() == frames[9]


def test_back_stops_at_step_zero_and_forward_stops_at_limit():
    sim = session()
    assert sim.back().step == 0 and not sim.can_go_back
    for _ in range(100):
        sim.forward()
    assert sim.frame.step == COMMON["max_steps"] and sim.finished


def test_same_seed_is_reproducible_and_matches_the_experiment_engine():
    config = build_config(COMMON, "baseline")
    first, second = SimulationSession(config), SimulationSession(config)
    for _ in range(15):
        a, b = first.forward(), second.forward()
    assert a == b
    population = build_population(config)
    for t in range(15):
        population.step(t)
    expected = float(population.policies[0, :, population.env.optimal_action].mean())
    assert a.p_opt == pytest.approx(expected)


def test_cl_only_ignores_beta():
    config = build_config({**COMMON, "beta": 0.9}, "cl_only")
    assert config.coupling.beta == 0.0 and config.coupling.name == "none"


def test_invalid_input_gives_readable_errors():
    with pytest.raises(ValueError, match="alpha \\+ beta"):
        build_config({**COMMON, "alpha": 0.6, "beta": 0.6}, "baseline")
    with pytest.raises(ValueError, match="Số ong"):
        build_config({**COMMON, "n_bees": 1}, "baseline")
    with pytest.raises(ValueError, match="thuật toán"):
        build_config(COMMON, "nope")
    with pytest.raises(ValueError):
        build_config({**COMMON, "alpha": "abc"}, "baseline")


def test_service_keeps_panels_in_step_and_validates():
    service = SimulationService()
    with pytest.raises(ValueError):
        service.forward()
    payload = {
        "common": COMMON,
        "panels": [{"algorithm": "baseline"}, {"algorithm": "ac1"}],
    }
    state = service.reset(payload)
    assert [p["frame"]["step"] for p in state["panels"]] == [0, 0]
    for _ in range(3):
        state = service.forward()
    assert [p["frame"]["step"] for p in state["panels"]] == [3, 3]
    assert [p["frame"]["step"] for p in service.back()["panels"]] == [2, 2]
    with pytest.raises(ValueError):
        service.reset({"common": COMMON, "panels": []})


def test_describe_lists_baseline_and_improved_methods():
    meta = describe()
    groups = {a["key"]: a["group"] for a in meta["algorithms"]}
    assert groups["baseline"] == "goc" and groups["ac1"] == "cai_tien"
