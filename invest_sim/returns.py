"""Generate Monte Carlo return paths from a returns configuration.

Currently one model: ``lognormal_iid``. Each asset's annual log-return is drawn
i.i.d. from Normal(log_mean, log_std), independently across years and paths. The
engine multiplies the portfolio by ``(1 + return)``, so we return the arithmetic
return ``exp(log_r) - 1``.
"""

import numpy as np


def generate_returns(returns_cfg: dict, n_years: int) -> np.ndarray:
    """Return an array of shape (n_paths, n_years, n_assets) of arithmetic returns."""
    model = returns_cfg["model"]
    if model != "lognormal_iid":
        raise ValueError(f"unknown returns model '{model}'")

    assets = returns_cfg["assets"]
    n_paths = int(returns_cfg["n_paths"])
    seed = int(returns_cfg["seed"])
    n_assets = len(assets)

    log_mean = np.array([a["log_mean"] for a in assets], dtype=float)
    log_std = np.array([a["log_std"] for a in assets], dtype=float)

    rng = np.random.default_rng(seed)
    # Draw log-returns: shape (n_paths, n_years, n_assets), broadcasting per-asset
    # mean/std across the first two axes.
    log_r = rng.normal(
        loc=log_mean,
        scale=log_std,
        size=(n_paths, n_years, n_assets),
    )
    return np.exp(log_r) - 1.0
