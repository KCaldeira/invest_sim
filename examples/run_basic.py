"""A minimal end-to-end run: simulate a path and score its utility.

Run from the project root:
    .venv/bin/python examples/run_basic.py
"""

import numpy as np

from invest_sim import State, simulate_path
from invest_sim import withdrawal, mortality, utility


def main():
    n_years = 30
    state = State(period=0, ages=[70], investments=[1_000_000.0])

    # Two-asset world would use a (n_years, 2) array; here one asset, +5%/yr.
    returns_path = np.full((n_years, 1), 0.05)

    final, history = simulate_path(
        state, returns_path, withdrawal_rule=withdrawal.fixed(60_000.0)
    )

    consumption = np.array([h["actual_withdrawal"] for h in history])
    ages = np.array([h["ages"][0] for h in history])
    survival = mortality.gompertz_survival(ages, h0=0.02, k=0.09, age0=70)

    u = utility.npv_utility(
        consumption, eta=2.0, rho=0.02, survival=survival
    )

    print(f"Final assets after {n_years} years: {final.total_assets:,.0f}")
    print(f"Total consumed: {consumption.sum():,.0f}")
    print(f"NPV of utility: {u:,.6f}")


if __name__ == "__main__":
    main()
