"""Optimize the constant withdrawal fraction to maximize expected utility.

We draw the Monte Carlo return paths once and reuse them across every fraction
evaluation (common random numbers), so the objective the optimizer sees is a
smooth, deterministic function of the fraction.
"""

import numpy as np
from scipy.optimize import minimize_scalar

from invest_sim import config as cfg
from invest_sim import objective
from invest_sim.returns import generate_returns


def optimize_fraction(config: dict) -> dict:
    """Find the fraction maximizing expected utility; return result + diagnostics."""
    strategy = config["strategy"]
    if strategy["type"] != "constant_fraction":
        raise ValueError(
            f"optimize_fraction only handles 'constant_fraction', got '{strategy['type']}'"
        )
    bounds = tuple(config["optimization"]["bounds"])

    n_years = cfg.n_years(config)
    returns_paths = generate_returns(config["returns"], n_years)
    weight = objective.survival_weights(config)

    def neg_utility(fraction: float) -> float:
        return -objective.expected_utility(config, fraction, returns_paths, weight)

    result = minimize_scalar(neg_utility, bounds=bounds, method="bounded")
    if not result.success:
        raise RuntimeError(f"optimization failed: {result.message}")

    best_fraction = float(result.x)
    consumption = objective.consumption_paths(config, best_fraction, returns_paths)
    pct = np.percentile(consumption, [10, 50, 90], axis=0)

    return {
        "fraction": best_fraction,
        "expected_utility": -float(result.fun),
        "n_paths": returns_paths.shape[0],
        "n_years": n_years,
        "consumption_p10": pct[0],
        "consumption_p50": pct[1],
        "consumption_p90": pct[2],
        "consumption_mean": consumption.mean(axis=0),
    }


def evaluate_fraction(config: dict, fraction: float) -> dict:
    """Evaluate expected utility at a single fraction (no optimization)."""
    n_years = cfg.n_years(config)
    returns_paths = generate_returns(config["returns"], n_years)
    weight = objective.survival_weights(config)
    return {
        "fraction": fraction,
        "expected_utility": objective.expected_utility(
            config, fraction, returns_paths, weight
        ),
        "n_paths": returns_paths.shape[0],
        "n_years": n_years,
    }
