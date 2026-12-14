# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Signals. Every signal is a pure function of `history`, the price panel truncated at the decision date, so a
signal cannot read the future even by accident: the future is not in its input."""

from __future__ import annotations

import numpy as np
import pandas as pd

from inertia.research.spec import SignalSpec


def _window(history: pd.DataFrame, rows: int, max_stale: int) -> pd.DataFrame:
    return history.iloc[-rows:].ffill(limit=max_stale) if max_stale > 0 else history.iloc[-rows:]


def momentum(history: pd.DataFrame, lookback: int, skip: int, max_stale: int = 5) -> pd.Series:
    """Total return from t-lookback to t-skip (the classic 12-1 momentum with lookback=252, skip=21)."""
    if len(history) <= lookback:
        return pd.Series(np.nan, index=history.columns)
    w = _window(history, lookback + 1, max_stale)
    return w.iloc[-1 - skip] / w.iloc[0] - 1.0


def risk_adjusted_momentum(history: pd.DataFrame, lookback: int, skip: int, max_stale: int = 5) -> pd.Series:
    """Momentum divided by realized volatility over the same formation window."""
    if len(history) <= lookback:
        return pd.Series(np.nan, index=history.columns)
    w = _window(history, lookback + 1, max_stale)
    formation = w.iloc[: len(w) - skip] if skip else w
    vol = formation.pct_change(fill_method=None).std() * np.sqrt(252)
    mom = formation.iloc[-1] / formation.iloc[0] - 1.0
    return mom / vol.where(vol > 0)


def trailing_vol(history: pd.DataFrame, window: int, max_stale: int = 5) -> pd.Series:
    w = _window(history, window + 1, max_stale)
    return w.pct_change(fill_method=None).std() * np.sqrt(252)


def compute_signal(spec: SignalSpec, history: pd.DataFrame, max_stale: int = 5) -> pd.Series:
    if spec.kind == "constant":
        return pd.Series(1.0, index=history.columns).where(history.iloc[-1].notna())
    if spec.kind in ("momentum", "time_series_momentum"):
        return momentum(history, spec.lookback_days, spec.skip_days, max_stale)
    if spec.kind == "risk_adjusted_momentum":
        return risk_adjusted_momentum(history, spec.lookback_days, spec.skip_days, max_stale)
    raise ValueError(f"unknown signal kind {spec.kind!r}")
