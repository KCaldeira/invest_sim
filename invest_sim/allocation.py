"""Allocation rules: how a desired total withdrawal is split across assets.

An allocation rule takes the current per-asset investment values and a desired
total withdrawal, and returns ``(withdrawals_by_asset, actual_withdrawal)``.

``actual_withdrawal`` may be less than desired when the portfolio cannot cover
it (the portfolio is drained to zero rather than going negative).
"""

import numpy as np


def proportional(investments: np.ndarray, desired_withdrawal: float):
    """Withdraw from each asset in proportion to its current value."""
    investments = np.asarray(investments, dtype=float)
    if desired_withdrawal < 0:
        raise ValueError(f"desired_withdrawal must be >= 0, got {desired_withdrawal}")

    total = investments.sum()
    if total <= 0:
        return np.zeros_like(investments), 0.0

    actual = min(desired_withdrawal, total)
    weights = investments / total
    return actual * weights, actual
