# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Bad-print removal for research panels.

The database keeps vendor data exactly as received (after corporate-action reconstruction). Research reads a
cleaned view: a price level that jumps by more than `threshold` (log) and then jumps back to where it started within
`max_span` trading days is a vendor error (a mis-keyed print, a split applied to a few rows only), not a market
move, so those days are blanked and the engine carries the last good price across them. Genuine crashes and
squeezes (AIG 2008, GME 2021) do not revert to the starting level and are left alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def bad_print_mask(prices: pd.Series, threshold: float = 0.35, max_span: int = 10, tolerance: float = 0.1) -> pd.Series:
    """True on days whose price sits on a temporary, fully reverted level shift."""
    s = prices.dropna()
    flags = pd.Series(False, index=prices.index)
    if len(s) < 3:
        return flags
    lr = np.log(s).diff().to_numpy()
    idx = s.index
    i = 1
    while i < len(lr):
        if abs(lr[i]) > threshold:
            for j in range(i + 1, min(i + 1 + max_span, len(lr))):
                if abs(lr[j]) > threshold and np.sign(lr[j]) != np.sign(lr[i]) and abs(lr[i:j + 1].sum()) < tolerance:
                    flags.loc[idx[i:j]] = True
                    i = j
                    break
        i += 1
    return flags


def clean_prices(prices: pd.DataFrame, threshold: float = 0.35, max_span: int = 10) -> tuple[pd.DataFrame, dict]:
    """Blank reverted level shifts in every column; return the cleaned panel and a per-ticker count."""
    cleaned = prices.copy()
    report: dict[str, int] = {}
    # only columns with at least one large move can contain a flagged segment
    lr = np.log(prices).diff().abs()
    for t in lr.columns[(lr > threshold).any()]:
        mask = bad_print_mask(prices[t], threshold, max_span)
        n = int(mask.sum())
        if n:
            cleaned.loc[mask, t] = np.nan
            report[t] = n
    return cleaned, report
