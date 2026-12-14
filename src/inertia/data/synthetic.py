# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Synthetic equity market with a known, planted momentum effect.

Real data can't tell you whether a backtester is right, because nobody knows the true answer. A synthetic market
can: each stock's expected return follows a slow AR(1) process, so past winners really do keep winning by a
known amount, and a correct momentum backtest must find it. With the persistence switched off it must find
nothing. The generator also produces the awkward parts of real data: volatility regimes, fat tails, stocks that
list late, stocks that delist with a loss, and occasional missing days.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass
class SyntheticConfig:
    n_assets: int = 300
    start: str = "2008-01-01"
    end: str = "2024-12-31"
    n_sectors: int = 11
    seed: int = 7
    market_drift: float = 0.07  # annualized
    market_vol: float = 0.15  # annualized, calm regime
    stress_vol_multiplier: float = 2.5
    p_enter_stress: float = 0.004  # daily regime transition probabilities
    p_exit_stress: float = 0.03
    sector_vol: float = 0.08
    idio_vol: float = 0.25
    tail_df: float = 5.0  # Student-t degrees of freedom for idiosyncratic shocks
    alpha_dispersion: float = 0.06  # annualized cross-sectional std of expected returns (the planted signal)
    alpha_persistence: float = 0.97  # monthly AR(1) coefficient of expected returns
    late_listing_frac: float = 0.25
    delisting_frac: float = 0.15
    delisting_return: float = -0.30
    missing_frac: float = 0.0005
    rf_annual: float = 0.02

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SyntheticMarket:
    securities: pd.DataFrame  # ticker, name, sector, beta
    prices: pd.DataFrame  # date x ticker, NaN outside listing life / on missing days
    volume: pd.DataFrame
    membership: pd.DataFrame  # ticker, start_date, end_date
    factors: pd.DataFrame  # Mkt-RF, RF
    true_alpha: pd.DataFrame  # month-end x ticker annualized expected return (ground truth)


def generate_market(cfg: SyntheticConfig | None = None) -> SyntheticMarket:
    cfg = cfg or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)
    dates = pd.bdate_range(cfg.start, cfg.end)
    T, N = len(dates), cfg.n_assets
    sqrt_252 = np.sqrt(252.0)

    # market factor with a two-state volatility regime
    stress = np.zeros(T, dtype=bool)
    u = rng.random(T)
    for t in range(1, T):
        stress[t] = (u[t] < cfg.p_enter_stress) if not stress[t - 1] else (u[t] >= cfg.p_exit_stress)
    vol_mult = np.where(stress, cfg.stress_vol_multiplier, 1.0)
    market = cfg.market_drift / 252 + cfg.market_vol / sqrt_252 * vol_mult * rng.standard_normal(T)

    sector = rng.integers(0, cfg.n_sectors, N)
    sector_ret = cfg.sector_vol / sqrt_252 * np.sqrt(vol_mult)[:, None] * rng.standard_normal((T, cfg.n_sectors))
    beta = np.clip(rng.normal(1.0, 0.3, N), 0.2, 2.0)

    # planted signal: monthly AR(1) expected returns
    month_codes = pd.factorize(dates.to_period("M"))[0]
    n_months = month_codes.max() + 1
    phi = cfg.alpha_persistence
    alpha = np.zeros((n_months, N))
    alpha[0] = cfg.alpha_dispersion * rng.standard_normal(N)
    for k in range(1, n_months):
        alpha[k] = phi * alpha[k - 1] + np.sqrt(1 - phi**2) * cfg.alpha_dispersion * rng.standard_normal(N)
    alpha_daily = alpha[month_codes] / 252

    df = cfg.tail_df
    t_scale = np.sqrt((df - 2) / df) if df > 2 else 1.0
    asset_idio = cfg.idio_vol * np.exp(rng.normal(0, 0.3, N))
    eps = (asset_idio / sqrt_252) * t_scale * rng.standard_t(df, size=(T, N))

    rets = beta[None, :] * market[:, None] + sector_ret[:, sector] + alpha_daily + eps
    rets = np.clip(rets, -0.9, 3.0)

    # listing lives
    first = np.zeros(N, dtype=int)
    last = np.full(N, T - 1, dtype=int)
    late = rng.random(N) < cfg.late_listing_frac
    first[late] = rng.integers(1, int(T * 0.7), late.sum())
    dead = rng.random(N) < cfg.delisting_frac
    lo = np.maximum(first[dead] + 260, int(T * 0.3))
    last[dead] = np.minimum(rng.integers(lo, lo + int(T * 0.7)), T - 2)
    for j in np.where(dead)[0]:
        rets[last[j], j] = cfg.delisting_return

    p0 = rng.uniform(10, 150, N)
    growth = np.cumprod(1 + rets, axis=0)
    prices = np.full((T, N), np.nan)
    for j in range(N):
        a, b = first[j], last[j]
        prices[a : b + 1, j] = p0[j] * growth[a : b + 1, j] / growth[a, j]
    missing = rng.random((T, N)) < cfg.missing_frac
    missing[first, np.arange(N)] = False
    missing[last, np.arange(N)] = False
    prices[missing] = np.nan

    tickers = [f"SYN{j:04d}" for j in range(N)]
    price_df = pd.DataFrame(prices, index=dates, columns=tickers)
    volume = pd.DataFrame(
        np.where(np.isnan(prices), np.nan, rng.lognormal(13.5, 0.6, (T, N))), index=dates, columns=tickers
    )
    securities = pd.DataFrame(
        {
            "ticker": tickers,
            "name": [f"Synthetic Co {j:04d}" for j in range(N)],
            "sector": [f"Sector {s:02d}" for s in sector],
            "beta": beta,
        }
    )
    membership = pd.DataFrame(
        {
            "ticker": tickers,
            "start_date": dates[first],
            "end_date": [None if last[j] == T - 1 else dates[last[j] + 1] for j in range(N)],
        }
    )
    rf_daily = cfg.rf_annual / 252
    factors = pd.DataFrame({"Mkt-RF": market - rf_daily, "RF": rf_daily}, index=dates)
    month_ends = pd.Series(dates).groupby(month_codes).max().values
    true_alpha = pd.DataFrame(alpha, index=pd.DatetimeIndex(month_ends), columns=tickers)
    return SyntheticMarket(securities, price_df, volume, membership, factors, true_alpha)
