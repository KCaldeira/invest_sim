import json

from invest_sim import optimize
from invest_sim.returns import generate_returns
from invest_sim import config as cfg, objective

SAMPLE = "configs/couple_constant_fraction.json"


def _small_config():
    config = json.load(open(SAMPLE))
    config["returns"]["n_paths"] = 500
    return config


def test_optimize_returns_interior_fraction():
    config = _small_config()
    result = optimize.optimize_fraction(config)
    lo, hi = config["optimization"]["bounds"]
    assert lo < result["fraction"] < hi


def test_optimum_beats_a_bad_fraction():
    config = _small_config()
    result = optimize.optimize_fraction(config)

    # Score a deliberately poor fraction with the same return draws.
    n_years = cfg.n_years(config)
    returns_paths = generate_returns(config["returns"], n_years)
    weight = objective.survival_weights(config)
    bad = objective.expected_utility(config, 0.49, returns_paths, weight)

    assert result["expected_utility"] >= bad
