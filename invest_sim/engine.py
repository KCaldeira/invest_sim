"""The core simulation engine.

``advance_one_step`` is the fundamental unit: it moves the portfolio forward one
period. ``simulate_path`` runs it over a sequence of per-period returns.

Order of operations within a period:
    1. Determine the desired withdrawal from the withdrawal rule.
    2. Allocate it across assets and remove it from the portfolio.
    3. Apply this period's asset returns to what remains.
    4. Optionally rebalance.

This is the "withdraw at the start of the period, then grow" convention.
"""

import numpy as np

from invest_sim.allocation import proportional
from invest_sim.state import State


def advance_one_step(
    state: State,
    returns: np.ndarray,
    withdrawal_rule,
    allocation_rule=proportional,
    rebalance_rule=None,
):
    """Advance the portfolio by one period.

    Parameters
    ----------
    state : State
        Current state.
    returns : np.ndarray
        Fractional return for each asset this period (0.07 = +7%).
    withdrawal_rule : callable
        ``state -> desired_total_withdrawal``.
    allocation_rule : callable
        ``(investments, desired) -> (withdrawals_by_asset, actual)``.
    rebalance_rule : callable or None
        Optional ``(investments, state) -> investments`` applied after returns.

    Returns
    -------
    (State, dict)
        The new state and an info record describing this period.
    """
    returns = np.asarray(returns, dtype=float)
    if returns.shape != state.investments.shape:
        raise ValueError(
            f"returns shape {returns.shape} does not match "
            f"investments shape {state.investments.shape}"
        )

    investments_start = state.investments
    desired = withdrawal_rule(state)
    withdrawals_by_asset, actual = allocation_rule(investments_start, desired)

    after_withdrawal = investments_start - withdrawals_by_asset
    after_returns = after_withdrawal * (1 + returns)

    if rebalance_rule is not None:
        after_returns = rebalance_rule(after_returns, state)

    new_state = State(
        period=state.period + 1,
        ages=state.ages + 1,
        investments=after_returns,
        last_withdrawal=actual,
    )

    info = {
        "period": state.period,
        "ages": state.ages.copy(),
        "investments_start": investments_start.copy(),
        "returns": returns.copy(),
        "desired_withdrawal": desired,
        "actual_withdrawal": actual,
        "withdrawals_by_asset": withdrawals_by_asset.copy(),
        "investments_end": after_returns.copy(),
        "total_assets_start": float(investments_start.sum()),
        "total_assets_end": float(after_returns.sum()),
    }
    return new_state, info


def simulate_path(
    initial_state: State,
    returns_path: np.ndarray,
    withdrawal_rule,
    allocation_rule=proportional,
    rebalance_rule=None,
):
    """Run the engine over a sequence of per-period returns.

    Parameters
    ----------
    initial_state : State
    returns_path : np.ndarray
        Shape ``(n_periods, n_assets)``; one row of returns per period.
    withdrawal_rule, allocation_rule, rebalance_rule
        Passed through to ``advance_one_step``.

    Returns
    -------
    (State, list[dict])
        The final state and the per-period info records.
    """
    returns_path = np.asarray(returns_path, dtype=float)
    if returns_path.ndim != 2:
        raise ValueError(
            f"returns_path must be 2-D (periods, assets), got shape {returns_path.shape}"
        )
    if returns_path.shape[1] != initial_state.investments.shape[0]:
        raise ValueError(
            f"returns_path has {returns_path.shape[1]} assets but state has "
            f"{initial_state.investments.shape[0]}"
        )

    state = initial_state
    history = []
    for returns in returns_path:
        state, info = advance_one_step(
            state,
            returns,
            withdrawal_rule,
            allocation_rule=allocation_rule,
            rebalance_rule=rebalance_rule,
        )
        history.append(info)
    return state, history
