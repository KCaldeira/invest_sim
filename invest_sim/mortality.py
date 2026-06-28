"""Mortality models: survival probabilities used to weight future utility.

We use a Gompertz hazard, where the instantaneous mortality rate rises
exponentially with age:

    h(age) = h0 * exp(k * (age - age0))

The discrete annual survival probability to the *start* of each period is the
product of (1 - hazard) over prior periods.
"""

import numpy as np


def gompertz_hazard(ages: np.ndarray, h0: float, k: float, age0: float = 0.0):
    """Annual hazard rate at each age.

    Parameters
    ----------
    ages : np.ndarray
        Age at the start of each period.
    h0 : float
        Baseline hazard at ``age0``.
    k : float
        Exponential growth rate of the hazard with age.
    age0 : float
        Reference age at which the hazard equals ``h0``.
    """
    ages = np.asarray(ages, dtype=float)
    if h0 < 0 or k < 0:
        raise ValueError(f"h0 and k must be >= 0, got h0={h0}, k={k}")
    return h0 * np.exp(k * (ages - age0))


def survival_from_hazard(hazard: np.ndarray) -> np.ndarray:
    """Survival probability to the start of each period from per-period hazard.

    ``survival[0] == 1`` (alive at the start). ``survival[t]`` is the
    probability of being alive at the start of period ``t``, i.e. the product of
    ``(1 - hazard[j])`` for ``j < t``.
    """
    hazard = np.asarray(hazard, dtype=float)
    if np.any((hazard < 0) | (hazard > 1)):
        raise ValueError("hazard values must lie in [0, 1]")
    survive_each = 1.0 - hazard
    cumulative = np.cumprod(survive_each)
    return np.concatenate([[1.0], cumulative[:-1]])


def gompertz_survival(ages: np.ndarray, h0: float, k: float, age0: float = 0.0):
    """Convenience: Gompertz survival curve directly from a sequence of ages."""
    hazard = np.clip(gompertz_hazard(ages, h0, k, age0), 0.0, 1.0)
    return survival_from_hazard(hazard)
