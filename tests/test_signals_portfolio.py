# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd
import pytest

from inertia.research.portfolio import build_weights, cap_weights
from inertia.research.signals import compute_signal, momentum, risk_adjusted_momentum
from inertia.research.spec import BacktestConfig, PortfolioSpec, SignalSpec


def test_momentum_skips_recent_days():
    idx = pd.bdate_range("2024-01-01", periods=11)
    p = pd.DataFrame({"A": np.arange(100, 111, dtype=float)}, index=idx)
    # lookback 10, skip 2: price 2 days ago (108) over price 10 days ago (100)
    assert momentum(p, 10, 2)["A"] == pytest.approx(108 / 100 - 1)


def test_momentum_needs_full_history():
    p = pd.DataFrame({"A": [1.0, 1.1, 1.2]}, index=pd.bdate_range("2024-01-01", periods=3))
    assert momentum(p, 5, 1).isna().all()


def test_risk_adjusted_momentum_prefers_smooth_winner():
    idx = pd.bdate_range("2024-01-01", periods=61)
    smooth = 100 * np.cumprod(np.r_[1, np.full(60, 1.002)])
    rng = np.random.default_rng(0)
    noisy = 100 * np.cumprod(np.r_[1, 1.002 + rng.normal(0, 0.03, 60)])
    noisy = noisy * smooth[-1] / noisy[-1]  # same total return
    p = pd.DataFrame({"S": smooth, "N": noisy}, index=idx)
    s = risk_adjusted_momentum(p, 60, 0)
    assert s["S"] > s["N"]


def test_constant_signal_only_for_priced_names():
    p = pd.DataFrame({"A": [1.0, 1.0], "B": [1.0, np.nan]}, index=pd.bdate_range("2024-01-01", periods=2))
    s = compute_signal(SignalSpec(kind="constant", lookback_days=2, skip_days=0), p)
    assert s["A"] == 1.0 and np.isnan(s["B"])


def test_quantile_long_short_weights():
    sig = pd.Series(np.arange(20, dtype=float), index=[f"T{i:02d}" for i in range(20)])
    elig = pd.Series(True, index=sig.index)
    w = build_weights(sig, elig, PortfolioSpec(long_quantile=0.1, short_quantile=0.1))
    assert set(w[w > 0].index) == {"T18", "T19"}
    assert set(w[w < 0].index) == {"T00", "T01"}
    assert w.sum() == pytest.approx(0.0)


def test_ineligible_names_are_never_selected():
    sig = pd.Series([5.0, 4.0, 3.0, 2.0], index=list("ABCD"))
    elig = pd.Series([False, True, True, True], index=sig.index)
    w = build_weights(sig, elig, PortfolioSpec(long_quantile=0.25))
    assert list(w.index) == ["B"]


def test_positive_selection_holds_cash_for_downtrends():
    sig = pd.Series([0.2, -0.1, 0.05, -0.3], index=list("ABCD"))
    w = build_weights(sig, pd.Series(True, index=sig.index), PortfolioSpec(selection="positive"))
    assert w.to_dict() == {"A": 0.25, "C": 0.25}


def test_cap_weights_redistributes():
    w = cap_weights(pd.Series([0.7, 0.2, 0.1], index=list("ABC")), 0.4)
    assert w.max() <= 0.4 + 1e-12
    assert w.sum() == pytest.approx(1.0)


def test_inverse_vol_weights():
    sig = pd.Series([3.0, 2.0, 1.0], index=list("ABC"))
    vol = pd.Series([0.1, 0.2, 0.4], index=list("ABC"))
    w = build_weights(sig, pd.Series(True, index=sig.index), PortfolioSpec(long_quantile=1.0, weighting="inverse_vol"), vol)
    assert w["A"] / w["B"] == pytest.approx(2.0)


def test_config_overrides_and_hash():
    c = BacktestConfig(universe="sp500", name="a")
    c2 = c.with_overrides({"signal.lookback_days": 126, "name": "b"})
    assert c2.signal.lookback_days == 126
    assert c.config_hash() == BacktestConfig(universe="sp500", name="zzz").config_hash()
    assert c.config_hash() != c2.config_hash()
    with pytest.raises(KeyError):
        c.with_overrides({"signal.nope": 1})
    with pytest.raises(ValueError):
        BacktestConfig(universe="x", signal={"lookback_days": 20, "skip_days": 20})
