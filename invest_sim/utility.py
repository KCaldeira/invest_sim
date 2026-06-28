"""Utility of consumption and the net-present-value objective.

The objective we ultimately maximize is the NPV of expected utility:

    U = sum_t  discount[t] * survival[t] * alpha[t] * crra(consumption[t], eta)

where
    discount[t] = 1 / (1 + rho) ** t      (pure time preference / impatience)
    survival[t]                           (probability of being alive)
    alpha[t]                              (age-specific quality-of-life weight)
    crra(c, eta)                          (CRRA per-period utility)

Each weight is a separate, optional layer; pass ``None`` to omit one.
"""

import numpy as np


def crra(consumption, eta: float = 2.0):
    """CRRA (isoelastic) per-period utility.

    ``eta == 1`` is log utility. Non-positive consumption yields ``-inf`` so
    that any path which runs the portfolio dry is strongly penalised.
    """
    consumption = np.asarray(consumption, dtype=float)
    if eta < 0:
        raise ValueError(f"eta must be >= 0, got {eta}")

    with np.errstate(divide="ignore", invalid="ignore"):
        if eta == 1:
            u = np.log(consumption)
        else:
            u = (consumption ** (1 - eta) - 1.0) / (1 - eta)
    u = np.where(consumption > 0, u, -np.inf)
    return u if u.ndim else float(u)


def discount_factors(n_periods: int, rho: float) -> np.ndarray:
    """Pure time-preference discount factors 1/(1+rho)^t for t = 0..n-1."""
    if rho < 0:
        raise ValueError(f"rho must be >= 0, got {rho}")
    t = np.arange(n_periods)
    return 1.0 / (1.0 + rho) ** t


def npv_utility(
    consumption: np.ndarray,
    eta: float = 2.0,
    rho: float = 0.0,
    survival: np.ndarray = None,
    alpha: np.ndarray = None,
) -> float:
    """Net present value of utility over a consumption path.

    Parameters
    ----------
    consumption : np.ndarray
        Per-period consumption (typically the actual withdrawals).
    eta : float
        CRRA risk-aversion / elasticity parameter.
    rho : float
        Pure rate of time preference.
    survival : np.ndarray or None
        Per-period survival probability. Omitted -> 1 each period.
    alpha : np.ndarray or None
        Per-period age-specific quality-of-life weight. Omitted -> 1.
    """
    consumption = np.asarray(consumption, dtype=float)
    n = len(consumption)

    weight = discount_factors(n, rho)
    if survival is not None:
        survival = np.asarray(survival, dtype=float)
        if len(survival) != n:
            raise ValueError(f"survival has length {len(survival)}, expected {n}")
        weight = weight * survival
    if alpha is not None:
        alpha = np.asarray(alpha, dtype=float)
        if len(alpha) != n:
            raise ValueError(f"alpha has length {len(alpha)}, expected {n}")
        weight = weight * alpha

    return float(np.sum(weight * crra(consumption, eta)))
