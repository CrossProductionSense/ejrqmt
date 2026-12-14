# free signals: https://194-242-56-10.sslip.io/m/gh
"""Portfolio construction: from a cross-section of signal values to target weights."""

from __future__ import annotations

import numpy as np
import pandas as pd

from inertia.research.spec import PortfolioSpec


def cap_weights(w: pd.Series, cap: float | None, max_iter: int = 100) -> pd.Series:
    """Cap each weight at `cap` and redistribute the excess pro rata over the uncapped names (same total)."""
    if cap is None or w.empty:
        return w
    total = w.sum()
    if cap * len(w) < total - 1e-12:  # infeasible: equal weight is the closest feasible answer
        return pd.Series(total / len(w), index=w.index)
    w = w.copy()
    for _ in range(max_iter):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        free = ~over & (w < cap)
        if not free.any():
            break
        w[free] += excess * w[free] / w[free].sum()
    return w


def _leg(names: pd.Index, weighting: str, vol: pd.Series | None) -> pd.Series:
    if len(names) == 0:
        return pd.Series(dtype=float)
    if weighting == "inverse_vol" and vol is not None:
        inv = 1.0 / vol.reindex(names)
        inv = inv.replace([np.inf, -np.inf], np.nan)
        inv = inv.fillna(inv.median() if inv.notna().any() else 1.0)
        return inv / inv.sum()
    return pd.Series(1.0 / len(names), index=names)


def build_weights(
    signal: pd.Series, eligible: pd.Series, spec: PortfolioSpec, vol: pd.Series | None = None
) -> pd.Series:
    """Return target weights (fractions of NAV) for the eligible names; long leg sums to +1, short leg to -1
    (or less for the 'positive' rule, which holds cash for names with a negative trend)."""
    s = signal[eligible.reindex(signal.index, fill_value=False)]
    s = s[np.isfinite(s)]
    if s.empty:
        return pd.Series(dtype=float)
    s = s.sort_index()  # deterministic tie-breaking by ticker

    shorts = pd.Index([])
    if spec.selection == "quantile":
        order = s.sort_values(ascending=False, kind="mergesort")
        n = len(order)
        n_long = max(1, int(round(n * spec.long_quantile)))
        n_short = max(1, int(round(n * spec.short_quantile))) if spec.short_quantile > 0 else 0
        if n_long + n_short > n:
            n_short = max(0, n - n_long)
        longs = order.index[:n_long]
        if n_short:
            shorts = order.index[n - n_short :]
        long_w = cap_weights(_leg(longs, spec.weighting, vol), spec.max_weight)
    elif spec.selection == "positive":
        # time-series rule: each eligible name gets 1/N of capital if its trend is positive, otherwise that slice
        # stays in cash (or is shorted when short_quantile > 0)
        base = _leg(s.index, spec.weighting, vol)
        long_w = base[s > 0]
        if spec.short_quantile > 0:
            shorts = s.index[s < 0]
            return pd.concat([long_w, -base[shorts]])
        return long_w
    else:  # all
        long_w = cap_weights(_leg(s.index, spec.weighting, vol), spec.max_weight)

    if len(shorts):
        short_w = -cap_weights(_leg(shorts, spec.weighting, vol), spec.max_weight)
        return pd.concat([long_w, short_w])
    return long_w
