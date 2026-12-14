# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""End-to-end check against ground truth: the backtester must find a planted momentum effect and must not find one
when there is none."""

import numpy as np

from inertia.research.engine import run_backtest
from inertia.research.metrics import summarize
from inertia.research.spec import BacktestConfig
from inertia.research.sweep import run_sweep

from .conftest import small_market, to_market_data

LS = BacktestConfig(
    universe="synthetic",
    start="2011-06-01",
    portfolio={"short_quantile": 0.2, "long_quantile": 0.2, "min_price": 1.0},
    costs={"spread_bps": 0, "commission_bps": 0},
)


def test_planted_momentum_is_recovered():
    m = small_market(dispersion=0.2, seed=3, n_assets=200)
    s = summarize(run_backtest(to_market_data(m), LS).daily)
    assert s["sharpe"] > 1.5, s


def test_no_false_discovery_without_persistence():
    # same market, but expected returns are redrawn every month: past winners carry no information
    m = small_market(dispersion=0.2, seed=3, n_assets=200, persistence=0.0)
    s = summarize(run_backtest(to_market_data(m), LS).daily)
    assert abs(s["sharpe"]) < 1.2, s  # about 3.5 standard errors of a Sharpe estimate over 8.5 years


def test_generator_is_deterministic():
    a, b = small_market(seed=5), small_market(seed=5)
    np.testing.assert_array_equal(a.prices.to_numpy(), b.prices.to_numpy())


def test_generator_has_lifecycle_events(synthetic):
    assert synthetic.membership["end_date"].notna().any()  # delistings
    assert (synthetic.membership["start_date"] > synthetic.prices.index[0]).any()  # late listings


def test_sweep_reports_every_combination(market_data):
    grid = {"signal.lookback_days": [126, 252], "portfolio.long_quantile": [0.1, 0.2]}
    df = run_sweep(market_data, LS, grid, workers=1)
    assert len(df) == 4
    assert df["deflated_sharpe"].between(0, 1).all()
    assert df.attrs["n_trials"] == 4
