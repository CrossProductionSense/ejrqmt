# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import math

import numpy as np
import pandas as pd
import pytest

from inertia.research import metrics as m


def series(values, start="2020-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def test_cagr_and_vol_of_constant_return():
    r = series([0.001] * 252)
    assert m.cagr(r) == pytest.approx(1.001**252 - 1)
    assert m.annualized_vol(r) == pytest.approx(0.0, abs=1e-12)


def test_cagr_monthly_periods():
    r = series([0.01] * 12)
    assert m.cagr(r, periods=12) == pytest.approx(1.01**12 - 1)


def test_sharpe_uses_excess_returns():
    rng = np.random.default_rng(0)
    r = series(rng.normal(0.0005, 0.01, 1000))
    rf = 0.0002
    expected = (r - rf).mean() / (r - rf).std(ddof=1) * math.sqrt(252)
    assert m.sharpe_ratio(r, rf) == pytest.approx(expected)
    assert m.sharpe_ratio(r, rf) < m.sharpe_ratio(r)


def test_max_drawdown_known_path():
    r = series([0.10, -0.50, 0.20])  # wealth 1.10, 0.55, 0.66
    assert m.max_drawdown(r) == pytest.approx(-0.5)


def test_drawdown_counts_initial_capital_as_peak():
    r = series([-0.10, 0.05])
    assert m.max_drawdown(r) == pytest.approx(-0.10)


def test_drawdown_duration():
    r = series([0.1, -0.1, 0.01, 0.01, 0.2, -0.01])
    # underwater from day 2 until the new high on day 5 (3 days), then 1 day at the end
    assert m.max_drawdown_duration(r) == 3


def test_var_cvar():
    r = series(list(np.linspace(-0.05, 0.05, 101)))
    var, cvar = m.var_cvar(r, 0.95)
    assert var == pytest.approx(0.045, abs=1e-3)
    assert cvar > var


def test_sortino_ignores_upside_volatility():
    a = series([0.02, -0.01] * 50)
    b = series([0.05, -0.01, -0.01, 0.0] * 25)
    assert m.sortino_ratio(a) > 0 and m.sortino_ratio(b) > 0


def test_beta_alpha_recovers_linear_relation():
    rng = np.random.default_rng(1)
    b = series(rng.normal(0.0004, 0.01, 2000))
    r = 0.0001 + 1.5 * b + series(rng.normal(0, 0.002, 2000))
    beta, alpha = m.beta_alpha(r, b)
    assert beta == pytest.approx(1.5, abs=0.03)
    assert alpha == pytest.approx(0.0001 * 252, abs=0.02)


def test_psr_and_deflation():
    rng = np.random.default_rng(2)
    r = series(rng.normal(0.0008, 0.01, 2500))
    psr = m.probabilistic_sharpe_ratio(r)
    assert 0.9 < psr <= 1.0
    dsr = m.deflated_sharpe_ratio(r, n_trials=100, trial_sharpe_variance=(0.5 / math.sqrt(252)) ** 2)
    assert dsr < psr


def test_expected_max_sharpe_grows_with_trials():
    v = 0.01
    assert m.expected_max_sharpe(10, v) < m.expected_max_sharpe(100, v) < m.expected_max_sharpe(1000, v)
    assert m.expected_max_sharpe(1, v) == 0.0


def test_summarize_benchmark_only_over_its_life():
    idx = pd.bdate_range("2020-01-01", periods=600)
    daily = pd.DataFrame(
        {
            "gross": 0.0005, "net": 0.0004, "cost": 0.0, "borrow": 0.0, "turnover": 0.0, "rf": 0.0,
            "benchmark": [np.nan] * 200 + [0.0003] * 400, "long_exposure": 1.0, "short_exposure": 0.0, "positions": 10,
        },
        index=idx,
    )
    out = m.summarize(daily)
    assert out["bench_start"] == str(idx[200].date())
    assert out["bench_cagr"] == pytest.approx(1.0003**252 - 1, rel=1e-4)  # summary values are rounded
