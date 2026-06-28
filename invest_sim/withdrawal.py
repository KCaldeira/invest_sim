"""Withdrawal rules: how much total to withdraw in a period.

A withdrawal rule is a callable taking a ``State`` and returning the desired
total withdrawal (a float). Rules are built by the small factory functions
below so they can be parameterised and then composed into the engine.
"""

from invest_sim.state import State


def fixed(amount: float):
    """Withdraw the same amount every period."""
    if amount < 0:
        raise ValueError(f"amount must be >= 0, got {amount}")

    def rule(state: State) -> float:
        return amount

    return rule


def fixed_fraction(fraction: float):
    """Withdraw a constant fraction of current total assets each period."""
    if not 0 <= fraction <= 1:
        raise ValueError(f"fraction must be in [0, 1], got {fraction}")

    def rule(state: State) -> float:
        return fraction * state.total_assets

    return rule


def declining(decline_rate: float):
    """Withdraw the previous period's amount, reduced by ``decline_rate``.

    ``decline_rate = 0.035`` means each period's withdrawal is 3.5% lower than
    the last. The first period (``last_withdrawal == 0``) yields 0; seed it via
    ``State.last_withdrawal`` if a nonzero start is wanted.
    """
    if not 0 <= decline_rate <= 1:
        raise ValueError(f"decline_rate must be in [0, 1], got {decline_rate}")

    def rule(state: State) -> float:
        return state.last_withdrawal * (1 - decline_rate)

    return rule
