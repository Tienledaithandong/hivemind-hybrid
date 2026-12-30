import pytest

from hivemind.config import Config


@pytest.fixture
def small_config() -> Config:
    """A fast configuration for unit tests."""
    return Config.from_dict(
        {
            "population": {"runs": 8, "size": 12},
            "rl": {"alpha": 0.1},
            "coupling": {"name": "success", "beta": 0.3},
            "train": {"steps": 60, "horizon_c": None, "log_every": 20},
            "seed": 3,
        }
    )
