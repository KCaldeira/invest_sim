"""Load and validate a JSON simulation configuration.

We fail fast: every required key is checked at load time and any inconsistency
(unknown sex, asset names that do not match the portfolio, etc.) raises
immediately. There are no silent defaults for things the user must specify.
"""

import json

import numpy as np


def load_config(path: str) -> dict:
    """Read a config JSON file, validate it, and return it as a dict."""
    with open(path) as f:
        config = json.load(f)
    validate_config(config)
    return config


def _require(d: dict, key: str, where: str):
    if key not in d:
        raise ValueError(f"config missing required key '{key}' in {where}")
    return d[key]


def validate_config(config: dict) -> None:
    """Raise ValueError on anything malformed or inconsistent."""
    household = _require(config, "household", "config")
    people = _require(household, "people", "household")
    if not people:
        raise ValueError("household.people must be non-empty")

    mortality = _require(config, "mortality", "config")
    by_sex = _require(mortality, "by_sex", "mortality")
    for person in people:
        _require(person, "name", "a person")
        _require(person, "age", f"person {person.get('name')}")
        sex = _require(person, "sex", f"person {person.get('name')}")
        if sex not in by_sex:
            raise ValueError(
                f"person {person['name']} has sex '{sex}' with no entry in "
                f"mortality.by_sex (have {sorted(by_sex)})"
            )
    for sex, params in by_sex.items():
        for key in ("q0", "k", "age0"):
            _require(params, key, f"mortality.by_sex.{sex}")

    _require(_require(config, "horizon", "config"), "max_age", "horizon")

    returns = _require(config, "returns", "config")
    assets = _require(returns, "assets", "returns")
    if not assets:
        raise ValueError("returns.assets must be non-empty")
    for asset in assets:
        for key in ("name", "log_mean", "log_std"):
            _require(asset, key, "an asset in returns.assets")
    for key in ("model", "n_paths", "seed"):
        _require(returns, key, "returns")

    portfolio = _require(config, "portfolio", "config")
    initial = _require(portfolio, "initial", "portfolio")
    asset_names = [a["name"] for a in assets]
    if set(initial) != set(asset_names):
        raise ValueError(
            f"portfolio.initial keys {sorted(initial)} must exactly match "
            f"returns.assets names {sorted(asset_names)}"
        )

    utility = _require(config, "utility", "config")
    for key in ("eta", "rho"):
        _require(utility, key, "utility")

    strategy = _require(config, "strategy", "config")
    _require(strategy, "type", "strategy")
    _require(strategy, "params", "strategy")


def asset_names(config: dict) -> list:
    """Asset names in column order (defines the engine's array ordering)."""
    return [a["name"] for a in config["returns"]["assets"]]


def initial_investments(config: dict) -> np.ndarray:
    """Initial per-asset investment values, ordered to match asset_names."""
    initial = config["portfolio"]["initial"]
    return np.array([float(initial[name]) for name in asset_names(config)], dtype=float)


def n_years(config: dict) -> int:
    """Number of periods to simulate: until the youngest reaches max_age."""
    max_age = config["horizon"]["max_age"]
    youngest = min(p["age"] for p in config["household"]["people"])
    years = int(max_age - youngest)
    if years <= 0:
        raise ValueError(
            f"horizon.max_age ({max_age}) must exceed the youngest age ({youngest})"
        )
    return years
