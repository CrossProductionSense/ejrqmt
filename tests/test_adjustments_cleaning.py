# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd
import pytest

from inertia.data.adjustments import (
    build_history,
    parse_split_factor,
    split_factor,
    total_return_index,
    vendor_adjusted_for,
)
from inertia.data.cleaning import bad_print_mask, clean_prices


def test_parse_split_factor():
    assert parse_split_factor("4:1") == 4.0
    assert parse_split_factor("1:10") == pytest.approx(0.1)
    assert parse_split_factor("3:2") == 1.5


def test_split_factor_applies_only_to_earlier_dates():
    idx = pd.bdate_range("2020-08-26", periods=5)  # split effective on the 4th row
    f = split_factor(idx, pd.Series({idx[3]: 4.0}))
    assert f.tolist() == [4.0, 4.0, 4.0, 1.0, 1.0]


def test_build_history_rebuilds_as_traded_prices():
    idx = pd.bdate_range("2020-08-26", periods=5)
    # vendor series restated for a 4:1 split on idx[3] (Apple 2020-08-31 style)
    bars = pd.DataFrame({"close": [125.0, 126.0, 124.8, 129.0, 134.2], "volume": [400.0] * 5}, index=idx)
    for c in ("open", "high", "low"):
        bars[c] = bars["close"]
    h = build_history("AAPL", bars, splits=pd.Series({idx[3]: 4.0}))
    assert h.prices["close"].iloc[2] == pytest.approx(124.8 * 4)  # as traded before the split
    assert h.prices["close"].iloc[3] == pytest.approx(129.0)
    assert h.prices["volume"].iloc[0] == pytest.approx(100.0)
    # the split day is a normal +3.4% day in the total-return index, not a -74% crash
    tr = h.prices["adj_close"]
    assert tr.iloc[3] / tr.iloc[2] - 1 == pytest.approx(129.0 / 124.8 - 1)
    assert set(h.actions["action_type"]) == {"split"}


def test_dividend_enters_total_return():
    idx = pd.bdate_range("2024-01-01", periods=3)
    close = pd.Series([100.0, 99.0, 100.0], index=idx)
    tr = total_return_index(close, pd.Series({idx[1]: 1.0}), pd.Series(dtype=float))
    assert tr.iloc[1] / tr.iloc[0] == pytest.approx((99.0 + 1.0) / 100.0)


def test_incremental_index_matches_full_rebuild():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2024-01-01", periods=40)
    close = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, 40)), index=idx)
    divs = pd.Series({idx[10]: 0.5, idx[30]: 0.6})
    splits = pd.Series({idx[25]: 2.0})
    close.iloc[25:] /= 2.0
    full = total_return_index(close, divs, splits)
    head = total_return_index(close.iloc[:20], divs, splits)
    tail = total_return_index(close.iloc[20:], divs, splits, base=float(head.iloc[-1]), prev_close=float(close.iloc[19]))
    np.testing.assert_allclose(pd.concat([head, tail]).to_numpy(), full.to_numpy())


def test_vendor_restatement_detection():
    idx = pd.bdate_range("2026-08-03", periods=12)
    split_day = idx[6]
    restated = pd.Series([47.0] * 6 + [46.0] * 6, index=idx)  # continuous across the split
    unrestated = pd.Series([94.0] * 6 + [46.0] * 6, index=idx)  # drops by the ratio
    assert vendor_adjusted_for(restated, split_day, 2.0)
    assert not vendor_adjusted_for(unrestated, split_day, 2.0)
    # tiny ratios (spin-offs, stock dividends) are trusted
    assert vendor_adjusted_for(unrestated, split_day, 1.03)


def test_unrestated_split_is_not_applied_twice():
    idx = pd.bdate_range("2026-08-03", periods=12)
    bars = pd.DataFrame({"close": [94.0] * 6 + [47.5] * 6, "volume": 1.0}, index=idx)
    h = build_history("MNST", bars, splits=pd.Series({idx[6]: 2.0}))
    assert h.prices["close"].iloc[0] == pytest.approx(94.0)
    assert h.meta["unrestated_splits"] == [str(idx[6].date())]
    tr = h.prices["adj_close"]
    assert tr.iloc[6] / tr.iloc[5] - 1 == pytest.approx(47.5 * 2 / 94.0 - 1)


def test_bad_print_removed_but_real_crash_kept():
    idx = pd.bdate_range("2024-01-01", periods=12)
    spike = pd.Series([100, 101, 50, 51, 100, 102, 103, 104, 105, 106, 107, 108], index=idx, dtype=float)
    crash = pd.Series([100, 101, 50, 49, 48, 47, 46, 45, 44, 43, 42, 41], index=idx, dtype=float)
    assert bad_print_mask(spike).tolist()[2:4] == [True, True]
    assert not bad_print_mask(crash).any()
    cleaned, report = clean_prices(pd.DataFrame({"S": spike, "C": crash}))
    assert report == {"S": 2}
    assert cleaned["C"].notna().all()
