import numpy as np
import pytest

from invest_sim import State, advance_one_step, simulate_path
from invest_sim import allocation, withdrawal


def test_advance_one_step_withdraw_then_grow():
    state = State(period=0, ages=[70, 68], investments=[60.0, 40.0])
    # Withdraw 10 total (proportional: 6 from asset 0, 4 from asset 1), then +10%.
    new_state, info = advance_one_step(
        state, returns=[0.10, 0.10], withdrawal_rule=withdrawal.fixed(10.0)
    )
    # (100 - 10) * 1.1 == 99
    assert new_state.total_assets == pytest.approx(99.0)
    np.testing.assert_allclose(info["withdrawals_by_asset"], [6.0, 4.0])
    assert info["actual_withdrawal"] == pytest.approx(10.0)
    assert new_state.last_withdrawal == pytest.approx(10.0)
    np.testing.assert_array_equal(new_state.ages, [71, 69])


def test_withdrawal_capped_at_portfolio_value():
    state = State(period=0, ages=[90], investments=[5.0])
    new_state, info = advance_one_step(
        state, returns=[0.0], withdrawal_rule=withdrawal.fixed(10.0)
    )
    assert info["actual_withdrawal"] == pytest.approx(5.0)
    assert new_state.total_assets == pytest.approx(0.0)


def test_empty_portfolio_allocates_nothing():
    wd, actual = allocation.proportional(np.array([0.0, 0.0]), 10.0)
    np.testing.assert_array_equal(wd, [0.0, 0.0])
    assert actual == 0.0


def test_fixed_fraction_rule():
    state = State(period=0, ages=[65], investments=[100.0])
    new_state, info = advance_one_step(
        state, returns=[0.0], withdrawal_rule=withdrawal.fixed_fraction(0.04)
    )
    assert info["actual_withdrawal"] == pytest.approx(4.0)
    assert new_state.total_assets == pytest.approx(96.0)


def test_simulate_path_runs_and_records_history():
    state = State(period=0, ages=[70], investments=[100.0])
    returns_path = np.array([[0.05], [0.05], [0.05]])
    final, history = simulate_path(
        state, returns_path, withdrawal_rule=withdrawal.fixed(2.0)
    )
    assert len(history) == 3
    assert final.period == 3
    # Manual check of compounding with withdrawals.
    expected = 100.0
    for _ in range(3):
        expected = (expected - 2.0) * 1.05
    assert final.total_assets == pytest.approx(expected)


def test_returns_shape_mismatch_raises():
    state = State(period=0, ages=[70], investments=[100.0, 50.0])
    with pytest.raises(ValueError):
        advance_one_step(state, returns=[0.05], withdrawal_rule=withdrawal.fixed(1.0))


def test_negative_investments_rejected():
    with pytest.raises(ValueError):
        State(period=0, ages=[70], investments=[-1.0])
