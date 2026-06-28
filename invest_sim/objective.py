"""Turn a config + a withdrawal fraction into an expected NPV of utility.

This wires the existing engine, withdrawal/allocation rules, mortality, and
utility together into the couple objective described in the plan:

    U = mean over paths of
        sum_t  discount(t) * (S_male(t) + S_female(t)) * u(C_t)

where C_t is the household withdrawal in year t and each living person enjoys it
fully ("shared" consumption). The summed-survival array is passed straight to
``utility.npv_utility`` as its per-period ``survival`` weight.
"""

import numpy as np

from invest_sim import config as cfg
from invest_sim import mortality, utility, withdrawal
from invest_sim.allocation import proportional
from invest_sim.engine import simulate_path
from invest_sim.state import State


def survival_weights(config: dict) -> np.ndarray:
    """Per-period summed survival probability across the household.

    Length is ``config.n_years``. Element 0 equals the number of people (all
    alive now); the series is non-increasing.
    """
    consumption_mode = config["utility"].get("consumption", "shared")
    if consumption_mode != "shared":
        raise ValueError(
            f"only 'shared' consumption is implemented, got '{consumption_mode}'"
        )

    n = cfg.n_years(config)
    by_sex = config["mortality"]["by_sex"]
    total = np.zeros(n, dtype=float)
    for person in config["household"]["people"]:
        params = by_sex[person["sex"]]
        ages = person["age"] + np.arange(n)
        total += mortality.gompertz_survival(
            ages, h0=params["q0"], k=params["k"], age0=params["age0"]
        )
    return total


def initial_state(config: dict) -> State:
    ages = np.array([p["age"] for p in config["household"]["people"]], dtype=float)
    return State(period=0, ages=ages, investments=cfg.initial_investments(config))


def consumption_paths(config: dict, fraction: float, returns_paths: np.ndarray):
    """Per-path consumption (household withdrawals), shape (n_paths, n_years)."""
    rule = withdrawal.fixed_fraction(fraction)
    base = initial_state(config)
    out = np.empty((returns_paths.shape[0], returns_paths.shape[1]), dtype=float)
    for i, path in enumerate(returns_paths):
        _, history = simulate_path(
            base, path, withdrawal_rule=rule, allocation_rule=proportional
        )
        out[i] = [h["actual_withdrawal"] for h in history]
    return out


def expected_utility(
    config: dict,
    fraction: float,
    returns_paths: np.ndarray,
    weight: np.ndarray,
) -> float:
    """Mean over paths of the couple NPV-of-utility for a given fraction."""
    eta = config["utility"]["eta"]
    rho = config["utility"]["rho"]
    consumption = consumption_paths(config, fraction, returns_paths)
    per_path = np.array(
        [
            utility.npv_utility(c, eta=eta, rho=rho, survival=weight)
            for c in consumption
        ]
    )
    return float(per_path.mean())
