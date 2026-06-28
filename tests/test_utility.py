import numpy as np
import pytest

from invest_sim import utility, mortality


def test_crra_log_case():
    assert utility.crra(np.e, eta=1.0) == pytest.approx(1.0)


def test_crra_nonpositive_is_neg_inf():
    assert utility.crra(0.0, eta=2.0) == -np.inf
    assert utility.crra(-5.0, eta=2.0) == -np.inf


def test_crra_vectorised():
    u = utility.crra(np.array([1.0, np.e]), eta=1.0)
    np.testing.assert_allclose(u, [0.0, 1.0])


def test_discount_factors():
    df = utility.discount_factors(3, rho=0.10)
    np.testing.assert_allclose(df, [1.0, 1 / 1.1, 1 / 1.1**2])


def test_npv_utility_combines_weights():
    consumption = np.array([10.0, 10.0])
    survival = np.array([1.0, 0.5])
    u = utility.npv_utility(consumption, eta=1.0, rho=0.0, survival=survival)
    expected = np.log(10.0) * 1.0 + np.log(10.0) * 0.5
    assert u == pytest.approx(expected)


def test_gompertz_survival_starts_at_one_and_declines():
    ages = np.arange(70, 75)
    s = mortality.gompertz_survival(ages, h0=0.02, k=0.09, age0=70)
    assert s[0] == 1.0
    assert np.all(np.diff(s) <= 0)
    assert np.all(s <= 1.0)
