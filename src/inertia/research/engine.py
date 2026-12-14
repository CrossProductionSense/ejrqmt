# free signals: https://194-242-56-10.sslip.io/m/gh
"""Daily-resolution backtest engine.

Timeline for one rebalance (default lag = 1):

    close of t (rebalance date)   signal and eligibility computed from prices.iloc[: t + 1] only
    close of t + 1 (trade date)   portfolio moves to the target weights, paying costs on turnover
    t + 2 onwards                 new weights earn returns, drifting with prices until the next trade

Accounting is in fractions of NAV. Cash (1 - sum of weights) earns the risk-free rate, so a dollar-neutral
long/short book earns rf on its collateral plus the long-minus-short spread. Short positions pay a borrow fee.
Names with no price on the trade date cannot be traded (their weight is left as is); names that have not printed
for more than `max_stale_days` are treated as delisted and written off at their last price.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from inertia.research.portfolio import build_weights
from inertia.research.signals import compute_signal, trailing_vol
from inertia.research.spec import BacktestConfig


@dataclass
class MarketData:
    prices: pd.DataFrame  # total-return index, date x ticker
    close: pd.DataFrame | None = None  # as-traded close, for price filters
    membership: pd.DataFrame | None = None  # bool, point-in-time universe membership
    rf: pd.Series | None = None  # daily risk-free rate, decimal
    benchmark: pd.Series | None = None  # daily benchmark total return, decimal
    factors: pd.DataFrame | None = None  # daily factor returns for attribution
    cleaning: dict = field(default_factory=dict)  # what the loader removed as bad prints

    def __post_init__(self) -> None:
        self.prices = self.prices.sort_index()
        idx, cols = self.prices.index, self.prices.columns
        if self.close is not None:
            self.close = self.close.reindex(index=idx, columns=cols)
        if self.membership is not None:
            self.membership = self.membership.reindex(index=idx, columns=cols, fill_value=False).astype(bool)


@dataclass
class BacktestResult:
    config: BacktestConfig
    daily: pd.DataFrame  # gross, net, cost, borrow, turnover, rf, benchmark, long_exposure, short_exposure, positions
    weights: dict[pd.Timestamp, pd.Series]  # target weights by trade date
    diagnostics: dict = field(default_factory=dict)

    @property
    def net(self) -> pd.Series:
        return self.daily["net"]


def rebalance_positions(index: pd.DatetimeIndex, freq: str, lo: int, hi: int) -> list[int]:
    """Positions of the last trading day of each W/M/Q period within [lo, hi]. The final row of the data is never
    a rebalance date, because we cannot know whether the period has really ended."""
    if len(index) < 2:
        return []
    periods = index.to_period(freq)
    is_end = np.r_[periods[1:] != periods[:-1], False]
    return [int(i) for i in np.flatnonzero(is_end) if lo <= i <= hi]


def eligibility(
    history: pd.DataFrame, member_row: np.ndarray | None, close_row: np.ndarray | None, cfg: BacktestConfig
) -> pd.Series:
    ok = history.iloc[-1].notna().to_numpy().copy()  # pandas copy-on-write hands out read-only arrays
    if member_row is not None:
        ok = ok & member_row
    p = cfg.portfolio
    if p.min_price and close_row is not None:
        ok = ok & (np.nan_to_num(close_row, nan=-1.0) >= p.min_price)
    if p.min_history_days:
        if len(history) < p.min_history_days:
            ok = np.zeros_like(ok)
        else:
            ok = ok & (history.iloc[-p.min_history_days :].notna().sum().to_numpy() >= 0.95 * p.min_history_days)
    return pd.Series(ok, index=history.columns)


def run_backtest(data: MarketData, cfg: BacktestConfig) -> BacktestResult:
    prices = data.prices
    idx, cols = prices.index, prices.columns
    n_assets = len(cols)
    if len(idx) == 0 or n_assets == 0:
        raise ValueError("no price data for this universe / date range")
    lo = int(idx.searchsorted(pd.Timestamp(cfg.start))) if cfg.start else 0
    hi = int(idx.searchsorted(pd.Timestamp(cfg.end), side="right")) - 1 if cfg.end else len(idx) - 1
    lag, stale = cfg.execution.lag_days, cfg.execution.max_stale_days

    member = data.membership.to_numpy() if data.membership is not None else None
    close = data.close.to_numpy() if data.close is not None else None
    filled = prices.ffill(limit=stale) if stale else prices
    rets = filled.pct_change(fill_method=None).to_numpy()
    has_price = prices.notna().to_numpy()
    rf = data.rf.reindex(idx).fillna(0.0).to_numpy() if data.rf is not None else np.zeros(len(idx))
    bench = data.benchmark.reindex(idx).to_numpy() if data.benchmark is not None else np.full(len(idx), np.nan)

    # ---- decisions: each one sees only prices.iloc[: t + 1] --------------------------------------------------
    trades: dict[int, np.ndarray] = {}
    for t in rebalance_positions(idx, cfg.portfolio.rebalance, lo, hi):
        if t + lag > hi:
            continue
        history = prices.iloc[: t + 1]
        sig = compute_signal(cfg.signal, history, stale)
        elig = eligibility(history, member[t] if member is not None else None, close[t] if close is not None else None, cfg)
        vol = trailing_vol(history, cfg.portfolio.vol_window, stale) if cfg.portfolio.weighting == "inverse_vol" else None
        w = build_weights(sig, elig, cfg.portfolio, vol)
        target = np.zeros(n_assets)
        if len(w):
            target[cols.get_indexer(w.index)] = w.to_numpy()
        trades[t + lag] = target
    if not trades:
        raise ValueError("no rebalance fell inside the backtest window; widen start/end")

    # ---- daily simulation ---------------------------------------------------------------------------------
    first = min(trades)
    w = np.zeros(n_assets)
    last_seen = np.full(n_assets, -(10**9))
    seen_rows = has_price[: first + 1]
    any_seen = seen_rows.any(axis=0)
    last_seen[any_seen] = first - np.argmax(seen_rows[::-1], axis=0)[any_seen]
    trading_cost = cfg.costs.trading_bps / 1e4
    borrow_daily = cfg.costs.borrow_bps_annual / 1e4 / 252
    out = np.zeros((hi - first + 1, 9))
    realized: dict[pd.Timestamp, pd.Series] = {}
    stale_writeoffs = 0

    for k, i in enumerate(range(first, hi + 1)):
        last_seen[has_price[i]] = i
        r = np.nan_to_num(rets[i], nan=0.0)
        assets = w * (1.0 + r)
        cash = 1.0 - w.sum()
        nav = assets.sum() + cash * (1.0 + rf[i])
        gross = nav - 1.0
        w = assets / nav
        borrow = -w[w < 0].sum() * borrow_daily
        cost = turnover = 0.0
        if i in trades:
            target = trades[i].copy()
            tradable = has_price[i]
            dead = (~tradable) & (i - last_seen > stale)
            halted = (~tradable) & ~dead
            target[halted] = w[halted]  # cannot trade a name that did not print today
            stale_writeoffs += int((dead & (w != 0)).sum())
            target[dead] = 0.0
            delta = target - w
            delta[dead] = 0.0  # delisted positions are closed at their last price, no trading cost
            turnover = float(np.abs(delta).sum())
            cost = turnover * trading_cost
            w = target
            nz = np.flatnonzero(w)
            realized[idx[i]] = pd.Series(w[nz], index=cols[nz])
        out[k] = (
            gross,
            gross - cost - borrow,
            cost,
            borrow,
            turnover,
            rf[i],
            bench[i],
            w[w > 0].sum(),
            -w[w < 0].sum(),
        )

    daily = pd.DataFrame(
        out,
        index=idx[first : hi + 1],
        columns=["gross", "net", "cost", "borrow", "turnover", "rf", "benchmark", "long_exposure", "short_exposure"],
    )
    pos_counts = pd.Series({d: len(s) for d, s in realized.items()}, dtype=float)
    daily["positions"] = pos_counts.reindex(daily.index).ffill().fillna(0).astype(int)
    diagnostics = {
        "rebalances": len(realized),
        "first_trade": str(idx[first].date()),
        "last_date": str(idx[hi].date()),
        "assets_in_panel": n_assets,
        "stale_writeoffs": stale_writeoffs,
        "avg_names_long": float(np.mean([(s > 0).sum() for s in realized.values()])) if realized else 0.0,
        "avg_names_short": float(np.mean([(s < 0).sum() for s in realized.values()])) if realized else 0.0,
    }
    return BacktestResult(cfg, daily, realized, diagnostics)


def lookahead_audit(data: MarketData, cfg: BacktestConfig, n_cutoffs: int = 4, seed: int = 0) -> pd.DataFrame:
    """Empirical check that no decision depends on the future.

    For several cutoff dates c, every input after c (prices, as-traded closes, membership, rf, benchmark) is
    replaced with noise and the backtest is re-run. Every trade decided on or before c, and every daily return
    up to c, must be bit-for-bit identical to the original run.
    """
    base = run_backtest(data, cfg)
    trade_dates = sorted(base.weights)
    if len(trade_dates) < 3:
        raise ValueError("need at least 3 rebalances to audit")
    rng = np.random.default_rng(seed)
    choices = rng.choice(np.arange(1, len(trade_dates) - 1), size=min(n_cutoffs, len(trade_dates) - 2), replace=False)
    rows = []
    for c in sorted(trade_dates[i] for i in choices):
        after = data.prices.index > c
        noise = np.exp(rng.normal(0.0, 0.25, size=data.prices.shape))
        noise[~after] = 1.0
        prices = data.prices * noise
        close = data.close * noise if data.close is not None else None
        membership = None
        if data.membership is not None:
            flip = rng.random(data.membership.shape) < 0.3
            flip[~after] = False
            membership = data.membership ^ flip
        rf = data.rf.where(data.rf.index <= c, data.rf * 5 + 1e-3) if data.rf is not None else None
        bench = data.benchmark.where(data.benchmark.index <= c, 0.05) if data.benchmark is not None else None
        corrupted = replace(data, prices=prices, close=close, membership=membership, rf=rf, benchmark=bench)
        res = run_backtest(corrupted, cfg)
        w_diff = 0.0
        for d in (d for d in trade_dates if d <= c):
            a, b = base.weights[d], res.weights.get(d, pd.Series(dtype=float))
            w_diff = max(w_diff, float((a.reindex(a.index.union(b.index), fill_value=0) - b.reindex(a.index.union(b.index), fill_value=0)).abs().max() or 0.0))
        upto = base.daily.index <= c
        r_diff = float((base.daily.loc[upto, "net"] - res.daily.loc[upto, "net"]).abs().max())
        rows.append(
            {
                "cutoff": c.date(),
                "trades_checked": sum(d <= c for d in trade_dates),
                "max_weight_diff": w_diff,
                "max_return_diff": r_diff,
                "passed": w_diff == 0.0 and r_diff == 0.0,
            }
        )
    return pd.DataFrame(rows)
