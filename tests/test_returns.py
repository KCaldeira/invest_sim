import numpy as np
import pytest

from invest_sim.returns import generate_returns


def _cfg(n_paths=2000, seed=0):
    return {
        "model": "lognormal_iid",
        "assets": [{"name": "stocks", "log_mean": 0.07, "log_std": 0.18}],
        "n_paths": n_paths,
        "seed": seed,
    }


def test_shape():
    r = generate_returns(_cfg(), n_years=30)
    assert r.shape == (2000, 30, 1)


def test_reproducible_for_fixed_seed():
    a = generate_returns(_cfg(seed=42), n_years=10)
    b = generate_returns(_cfg(seed=42), n_years=10)
    np.testing.assert_array_equal(a, b)


def test_log_return_moments():
    r = generate_returns(_cfg(n_paths=200_000), n_years=1)
    log_r = np.log1p(r)
    assert log_r.mean() == pytest.approx(0.07, abs=0.005)
    assert log_r.std() == pytest.approx(0.18, abs=0.005)


def test_unknown_model_raises():
    cfg = _cfg()
    cfg["model"] = "bogus"
    with pytest.raises(ValueError):
        generate_returns(cfg, n_years=5)
