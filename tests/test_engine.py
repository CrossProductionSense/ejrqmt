# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd
import pytest

from inertia.research.engine import MarketData, rebalance_positions, run_backtest
from inertia.research.spec import BacktestConfig

from .conftest import make_prices


def cfg(**kw):
    base = {
        "universe": "test",
        "signal": {"kind": "constant", "lookback_days": 2, "skip_days": 0},
        "portfolio": {"rebalance": "W", "selection": "all", "min_price": None, "min_history_days": 0},
        "costs": {"commission_bps": 0, "spread_bps": 0, "borrow_bps_annual": 0},
        "execution": {"lag_days": 0, "max_stale_days": 5},
    }
    for k, v in kw.items():
        base[k] = {**base.get(k, {}), **v} if isinstance(v, dict) else v
    return BacktestConfig.model_validate(base)


def test_rebalance_positions_are_period_ends_and_skip_last_row():
    idx = pd.bdate_range("2024-01-01", "2024-03-29")
    pos = rebalance_positions(idx, "M", 0, len(idx) - 1)
    assert [idx[p].strftime("%Y-%m-%d") for p in pos] == ["2024-01-31", "2024-02-29"]


def test_buy_and_hold_single_asset_matches_asset_returns():
    rets = [0.01, -0.02, 0.03, 0.0, 0.01, 0.02, -0.01, 0.005, 0.0, 0.01, 0.02, -0.03]
    prices = make_prices({"A": rets}, start="2024-01-01")  # Monday
    res = run_backtest(MarketData(prices), cfg())
    first = res.daily.index[0]
    asset = prices["A"].pct_change()
    after = res.daily.index > first
    np.testing.assert_allclose(res.daily.loc[after, "gross"], asset.loc[res.daily.index[after]], atol=1e-12)


def test_costs_charged_on_turnover():
    prices = make_prices({"A": [0.0] * 12}, start="2024-01-01")
    res = run_backtest(MarketData(prices), cfg(costs={"commission_bps": 2, "spread_bps": 8}))
    first = res.daily.iloc[0]
    assert first["turnover"] == pytest.approx(1.0)
    assert first["cost"] == pytest.approx(10 / 1e4)
    assert first["net"] == pytest.approx(-10 / 1e4)


def test_weights_drift_between_rebalances():
    prices = make_prices({"A": [0.0, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0], "B": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}, start="2024-01-04")
    res = run_backtest(MarketData(prices), cfg())
    # first trade on Fri 2024-01-05 at 50/50; A gains 10% on Monday, so the next trade (Fri) sells A back to 50%
    d = res.daily
    assert d.iloc[1]["gross"] == pytest.approx(0.05)
    nxt = d[d["turnover"] > 0].iloc[1]
    w_a = 0.5 * 1.1 / 1.05
    assert nxt["turnover"] == pytest.approx(2 * (w_a - 0.5))


def test_execution_lag_uses_old_weights_on_trade_day():
    rets = [0.0, 0.0, 0.0, 0.0, 0.05, 0.02, 0.0, 0.0, 0.0, 0.0]
    prices = make_prices({"A": rets}, start="2024-01-01")  # rebalance Fri 01-05, trade Mon 01-08 with lag 1
    res = run_backtest(MarketData(prices), cfg(execution={"lag_days": 1}))
    assert res.daily.index[0] == pd.Timestamp("2024-01-08")
    assert res.daily.iloc[0]["gross"] == pytest.approx(0.0)  # day of the trade: still in cash
    assert res.daily.iloc[1]["gross"] == pytest.approx(prices["A"].iloc[6] / prices["A"].iloc[5] - 1)  # +2% on Tue


def test_cash_earns_risk_free_rate():
    prices = make_prices({"A": [0.01] * 15}, start="2024-01-01")
    rf = pd.Series(0.0001, index=prices.index)
    # 'positive' with a negative constant would hold nothing; use a decreasing asset and time-series momentum
    falling = make_prices({"A": [-0.01] * 15}, start="2024-01-01")
    c = cfg(signal={"kind": "time_series_momentum", "lookback_days": 3, "skip_days": 0}, portfolio={"selection": "positive"})
    res = run_backtest(MarketData(falling, rf=rf), c)
    assert (res.daily["long_exposure"] == 0).all()
    np.testing.assert_allclose(res.daily["gross"], 0.0001)
    assert prices.shape == falling.shape


def test_long_short_pays_borrow_and_is_dollar_neutral():
    rng = np.random.default_rng(0)
    rets = {t: list(rng.normal(0.0, 0.01, 80)) for t in "ABCDEFGHIJ"}
    prices = make_prices(rets, start="2024-01-01")
    c = cfg(
        signal={"kind": "momentum", "lookback_days": 10, "skip_days": 0},
        portfolio={"selection": "quantile", "long_quantile": 0.2, "short_quantile": 0.2},
        costs={"borrow_bps_annual": 252},
    )
    res = run_backtest(MarketData(prices), c)
    # borrow accrues on the shorts held during the day; compare on days without a trade
    held = res.daily[(res.daily["short_exposure"] > 0) & (res.daily["turnover"] == 0)]
    assert len(held) > 0
    np.testing.assert_allclose(held["borrow"], held["short_exposure"] * 1e-4, rtol=1e-9)
    books = [w for w in res.weights.values() if len(w)]  # the first rebalance precedes the 10-day lookback
    assert books
    for w in books:
        assert w.sum() == pytest.approx(0.0, abs=1e-12)
        assert w[w > 0].sum() == pytest.approx(1.0)


def test_delisted_position_is_written_off_without_cost():
    a = [0.0] * 4 + [-0.30] + [np.nan] * 15
    b = [0.0] * 20
    prices = make_prices({"A": a, "B": b}, start="2024-01-01")
    res = run_backtest(MarketData(prices), cfg(costs={"spread_bps": 10}, execution={"max_stale_days": 2}))
    # A loses 30% while held, then stops printing; later trades drop it at no cost
    assert res.daily["gross"].min() == pytest.approx(-0.15)
    later = res.daily.iloc[10:]
    assert later["cost"].sum() == pytest.approx(0.0)
    assert res.diagnostics["stale_writeoffs"] >= 1


def test_halted_name_is_not_traded():
    a = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, np.nan, 0.0, 0.0, 0.0]
    prices = make_prices({"A": a, "B": [0.0] * 12}, start="2024-01-01")
    prices.iloc[9, 0] = np.nan  # A has no print on Friday 2024-01-12, a rebalance/trade day
    res = run_backtest(MarketData(prices), cfg())
    w = res.weights[pd.Timestamp("2024-01-12")]
    assert w["A"] == pytest.approx(0.5)  # kept at its drifted weight instead of being traded


def test_empty_window_raises():
    prices = make_prices({"A": [0.0] * 3}, start="2024-01-01")
    with pytest.raises(ValueError):
        run_backtest(MarketData(prices), cfg())
