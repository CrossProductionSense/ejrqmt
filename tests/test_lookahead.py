# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""The look-ahead audit must pass for the real engine and must catch a signal that peeks at the future."""

import numpy as np
import pandas as pd

from inertia.research import engine as engine_mod
from inertia.research.engine import MarketData, eligibility, lookahead_audit
from inertia.research.spec import BacktestConfig

CFG = BacktestConfig(universe="synthetic", start="2012-01-01", portfolio={"short_quantile": 0.1, "min_price": 1.0})


def test_audit_passes_for_engine(market_data):
    table = lookahead_audit(market_data, CFG, n_cutoffs=3, seed=1)
    assert table["passed"].all()
    assert (table["trades_checked"] > 0).all()


def test_audit_catches_a_leaky_signal(market_data, monkeypatch):
    full = market_data.prices

    def leaky(spec, history, max_stale=5):
        # "accidentally" uses the full panel: next month's return is visible at the decision date
        t = len(history) - 1
        fwd = full.iloc[min(t + 21, len(full) - 1)] / full.iloc[t] - 1
        return fwd

    monkeypatch.setattr(engine_mod, "compute_signal", leaky)

    # the audit corrupts a copy of the data; the leaky closure still reads `full`, so point it at the copy
    real_run = engine_mod.run_backtest

    def run_with_current(data, cfg):
        nonlocal full
        full = data.prices
        return real_run(data, cfg)

    monkeypatch.setattr(engine_mod, "run_backtest", run_with_current)
    table = engine_mod.lookahead_audit(market_data, CFG, n_cutoffs=3, seed=1)
    assert not table["passed"].all()


def test_price_filter_uses_as_traded_close():
    idx = pd.bdate_range("2024-01-01", periods=5)
    history = pd.DataFrame({"A": [10.0] * 5, "B": [10.0] * 5}, index=idx)
    # B was a $3 stock at the time (it later split 1:4 in reverse, so the restated history shows ~$12)
    close_row = np.array([10.0, 3.0])
    cfg = BacktestConfig(universe="x", portfolio={"min_price": 5.0, "min_history_days": 0})
    ok = eligibility(history, None, close_row, cfg)
    assert ok.tolist() == [True, False]


def test_membership_mask_is_respected(market_data):
    md = MarketData(
        prices=market_data.prices,
        close=market_data.close,
        membership=market_data.membership & False,
        rf=market_data.rf,
    )
    res = engine_mod.run_backtest(md, CFG)
    assert all(len(w) == 0 for w in res.weights.values())
