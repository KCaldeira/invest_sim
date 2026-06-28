import json

import numpy as np
import pytest

from invest_sim import config as cfg

SAMPLE = "configs/couple_constant_fraction.json"


def test_sample_loads_and_is_consistent():
    config = cfg.load_config(SAMPLE)
    assert cfg.asset_names(config) == ["stocks"]
    np.testing.assert_array_equal(cfg.initial_investments(config), [1_000_000.0])
    # max_age 110, youngest 65 -> 45 years.
    assert cfg.n_years(config) == 45


def test_missing_key_raises(tmp_path):
    config = json.load(open(SAMPLE))
    del config["utility"]
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        cfg.load_config(str(p))


def test_asset_portfolio_mismatch_raises(tmp_path):
    config = json.load(open(SAMPLE))
    config["portfolio"]["initial"] = {"bonds": 1000}
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        cfg.load_config(str(p))


def test_unknown_sex_raises(tmp_path):
    config = json.load(open(SAMPLE))
    config["household"]["people"][0]["sex"] = "other"
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        cfg.load_config(str(p))
