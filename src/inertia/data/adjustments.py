# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Corporate-action math: from vendor split-adjusted prices to as-traded prices and a total-return index.

Most free price feeds (Yahoo and its mirrors) restate every historical close for later splits, and report dividend
amounts on the same restated basis. Both leak future information into anything that looks at price *levels*: a
"close >= $5" filter evaluated in 2012 would already "know" about a 2020 split. So we:

1. rebuild the as-traded open/high/low/close/volume and cash dividend amounts from the split events,
2. build a total-return index forward from those raw inputs, CRSP-style:  (P_t * split_t + D_t) / P_{t-1}.

Returns from the index are unaffected by later corporate actions, so appending new days never restates history.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

EMPTY_ACTIONS = pd.DataFrame(columns=["date", "action_type", "value"])


@dataclass
class PriceHistory:
    ticker: str
    prices: pd.DataFrame  # index: date; open, high, low, close, volume (as traded), adj_close (total-return index)
    actions: pd.DataFrame = field(default_factory=lambda: EMPTY_ACTIONS.copy())  # date, action_type, value
    meta: dict = field(default_factory=dict)

    @property
    def empty(self) -> bool:
        return self.prices.empty


def parse_split_factor(text: str) -> float:
    """'4:1' -> 4.0 (new shares per old share); '1:10' (reverse split) -> 0.1."""
    num, den = str(text).split(":")
    return float(num) / float(den)


def split_factor(index: pd.DatetimeIndex, splits: pd.Series) -> pd.Series:
    """Product of split ratios strictly after each date: as_traded = split_adjusted * factor."""
    factor = pd.Series(1.0, index=index)
    for d, ratio in splits.items():
        factor[index < d] *= ratio
    return factor


def total_return_index(
    close: pd.Series,
    dividends: pd.Series,
    splits: pd.Series,
    base: float | None = None,
    prev_close: float | None = None,
) -> pd.Series:
    """Forward-built total-return index from as-traded closes, cash dividends and split ratios.

    With `prev_close`/`base` the index continues an existing stored series (incremental ingestion).
    """
    close = close.astype(float)
    div = dividends.reindex(close.index).fillna(0.0)
    spl = splits.reindex(close.index).fillna(1.0)
    prev = close.shift(1)
    if prev_close is not None:
        prev.iloc[0] = prev_close
    gross = (close * spl + div) / prev
    if prev_close is None:
        gross.iloc[0] = 1.0
    start = close.iloc[0] if base is None else base
    return start * gross.cumprod()


def vendor_adjusted_for(close: pd.Series, split_date: pd.Timestamp, ratio: float, window: int = 5) -> bool:
    """Did the vendor already restate pre-split prices for this split?

    In a restated series the price is continuous across the split date; in an un-restated one it drops by the split
    ratio. Medians of a few closes on each side make the test robust to an occasional bad print. Vendors sometimes
    lag on the most recent split, and applying it again would double-count it."""
    if abs(np.log(ratio)) < np.log(1.25):
        # spin-offs and stock dividends show up as tiny "splits" (e.g. 1.03); a few percent is inside normal price
        # noise, so the test cannot tell the cases apart and the vendor is trusted
        return True
    before = close[close.index < split_date].tail(window)
    after = close[close.index >= split_date].head(window)
    if before.empty or after.empty:
        return True
    jump = float(before.median() / after.median())
    if jump <= 0:
        return True
    return abs(np.log(jump)) <= abs(np.log(jump / ratio))


def build_history(
    ticker: str,
    bars: pd.DataFrame,
    splits: pd.Series | None = None,
    dividends: pd.Series | None = None,
    meta: dict | None = None,
) -> PriceHistory:
    """`bars`: date-indexed split-adjusted open/high/low/close/volume. `splits`: date -> ratio. `dividends`:
    date -> split-adjusted cash amount. Returns as-traded prices plus a total-return index."""
    splits = (splits if splits is not None else pd.Series(dtype=float)).astype(float)
    dividends = (dividends if dividends is not None else pd.Series(dtype=float)).astype(float)
    df = bars.copy()
    df = df[~df.index.duplicated(keep="last")]
    df = df[df["close"].notna() & (df["close"] > 0)].sort_index()
    df.index.name = "date"
    if df.empty:
        return PriceHistory(ticker, pd.DataFrame(), EMPTY_ACTIONS.copy(), meta or {})

    splits = splits[(splits > 0) & (splits != 1.0)].groupby(level=0).prod()
    dividends = dividends[dividends > 0].groupby(level=0).sum()

    # only undo restatements the vendor actually applied
    restated = pd.Series({d: r for d, r in splits.items() if vendor_adjusted_for(df["close"], d, r)}, dtype=float)
    unrestated = [str(pd.Timestamp(d).date()) for d in splits.index if d not in restated.index]
    meta = {**(meta or {}), "unrestated_splits": unrestated} if unrestated else (meta or {})

    factor = split_factor(df.index, restated)
    for col in ("open", "high", "low", "close"):
        if col in df:
            df[col] = df[col] * factor
    if "volume" in df:
        df["volume"] = df["volume"] / factor
    div_traded = dividends * split_factor(dividends.index, restated) if len(dividends) else dividends

    # only events that fall on a trading day in this window affect returns
    splits = splits[splits.index.isin(df.index)]
    div_traded = div_traded[div_traded.index.isin(df.index)]
    df["adj_close"] = total_return_index(df["close"], div_traded, splits)

    parts = [
        pd.DataFrame({"date": div_traded.index, "action_type": "dividend", "value": div_traded.values}),
        pd.DataFrame({"date": splits.index, "action_type": "split", "value": splits.values}),
    ]
    parts = [p for p in parts if len(p)]
    actions = (
        pd.concat(parts, ignore_index=True).sort_values(["date", "action_type"]).reset_index(drop=True)
        if parts
        else EMPTY_ACTIONS.copy()
    )
    return PriceHistory(ticker, df, actions, meta)
