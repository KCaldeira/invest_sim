"""The per-period simulation state."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class State:
    """Mutable state carried from one period to the next.

    Attributes
    ----------
    period : int
        Period index, starting at 0.
    ages : np.ndarray
        Age of each person in the household, in years.
    investments : np.ndarray
        Current value of each asset. One element per asset.
    last_withdrawal : float
        Total amount actually withdrawn in the previous period. 0 before the
        first period. Withdrawal rules may use this (e.g. a declining rule).
    """

    period: int
    ages: np.ndarray
    investments: np.ndarray
    last_withdrawal: float = 0.0

    def __post_init__(self):
        # Fail fast: normalise to float arrays and validate.
        self.ages = np.asarray(self.ages, dtype=float)
        self.investments = np.asarray(self.investments, dtype=float)
        if self.ages.ndim != 1:
            raise ValueError(f"ages must be 1-D, got shape {self.ages.shape}")
        if self.investments.ndim != 1:
            raise ValueError(
                f"investments must be 1-D, got shape {self.investments.shape}"
            )
        if np.any(self.investments < 0):
            raise ValueError(f"investments must be non-negative, got {self.investments}")

    @property
    def total_assets(self) -> float:
        return float(self.investments.sum())
