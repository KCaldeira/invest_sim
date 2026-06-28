import json

import numpy as np

from invest_sim import config as cfg
from invest_sim import objective
from invest_sim.returns import generate_returns

SAMPLE = "configs/couple_constant_fraction.json"


def _small_config():
    config = json.load(open(SAMPLE))
    config["returns"]["n_paths"] = 200
    return config


def test_survival_weights_start_at_two_and_decline():
    config = cfg.load_config(SAMPLE)
    w = objective.survival_weights(config)
    assert len(w) == cfg.n_years(config)
    assert w[0] == 2.0  # both alive at t=0
    assert np.all(np.diff(w) <= 1e-12)
    assert np.all(w >= 0)


def test_expected_utility_is_finite():
    config = _small_config()
    n_years = cfg.n_years(config)
    returns_paths = generate_returns(config["returns"], n_years)
    weight = objective.survival_weights(config)
    u = objective.expected_utility(config, 0.05, returns_paths, weight)
    assert np.isfinite(u)


def test_consumption_paths_shape():
    config = _small_config()
    n_years = cfg.n_years(config)
    returns_paths = generate_returns(config["returns"], n_years)
    c = objective.consumption_paths(config, 0.05, returns_paths)
    assert c.shape == (200, n_years)
    assert np.all(c >= 0)
