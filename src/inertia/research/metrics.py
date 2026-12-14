"""Performance and risk statistics on daily return series.

Conventions: returns are simple daily decimal returns; annualization uses 252 trading days; Sharpe and Sortino use
returns in excess of the daily risk-free rate when one is supplied.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

TRADING_DAYS = 252
_N = NormalDist()
EULER_GAMMA = 0.5772156649015329


def _excess(r: pd.Series, rf: pd.Series | float | None) -> pd.Series:
    if rf is None:
        return r
    if isinstance(rf, pd.Series):
        return r - rf.reindex(r.index).fillna(0.0)
    return r - rf


def total_return(r: pd.Series) -> float:
    return float((1 + r).prod() - 1)


def cagr(r: pd.Series, periods: int = TRADING_DAYS) -> float:
    if len(r) == 0:
        return float("nan")
    growth = float((1 + r).prod())
    return growth ** (periods / len(r)) - 1 if growth > 0 else -1.0


def annualized_vol(r: pd.Series, periods: int = TRADING_DAYS) -> float:
    return float(r.std(ddof=1) * math.sqrt(periods))


def sharpe_ratio(r: pd.Series, rf: pd.Series | float | None = None, periods: int = TRADING_DAYS) -> float:
    ex = _excess(r, rf)
    sd = ex.std(ddof=1)
    return float(ex.mean() / sd * math.sqrt(periods)) if sd > 0 else float("nan")


def sortino_ratio(r: pd.Series, rf: pd.Series | float | None = None, periods: int = TRADING_DAYS) -> float:
    ex = _excess(r, rf)
    downside = math.sqrt(float((np.minimum(ex, 0.0) ** 2).mean()))
    return float(ex.mean() / downside * math.sqrt(periods)) if downside > 0 else float("nan")


def drawdown_series(r: pd.Series) -> pd.Series:
    wealth = (1 + r).cumprod()
    peak = np.maximum.accumulate(np.r_[1.0, wealth.to_numpy()])[1:]  # starting capital counts as a peak
    return pd.Series(wealth.to_numpy() / peak - 1.0, index=r.index)


def max_drawdown(r: pd.Series) -> float:
    return float(drawdown_series(r).min()) if len(r) else float("nan")


def max_drawdown_duration(r: pd.Series) -> int:
    """Longest run of consecutive trading days spent below a previous high-water mark."""
    under = (drawdown_series(r) < 0).to_numpy()
    best = run = 0
    for u in under:
        run = run + 1 if u else 0
        best = max(best, run)
    return int(best)


def calmar_ratio(r: pd.Series) -> float:
    mdd = max_drawdown(r)
    return float(cagr(r) / abs(mdd)) if mdd < 0 else float("nan")


def var_cvar(r: pd.Series, level: float = 0.95) -> tuple[float, float]:
    """Historical one-day VaR and CVaR (expected shortfall), reported as positive losses."""
    q = float(np.quantile(r, 1 - level))
    tail = r[r <= q]
    return -q, float(-tail.mean()) if len(tail) else float("nan")


def monthly_returns(r: pd.Series) -> pd.Series:
    return (1 + r).groupby(r.index.to_period("M")).prod() - 1


def beta_alpha(r: pd.Series, bench: pd.Series, rf: pd.Series | float | None = None) -> tuple[float, float]:
    df = pd.concat([_excess(r, rf), _excess(bench, rf)], axis=1, keys=["r", "b"]).dropna()
    if len(df) < 3 or df["b"].var() == 0:
        return float("nan"), float("nan")
    beta = float(df["r"].cov(df["b"]) / df["b"].var())
    alpha = float((df["r"].mean() - beta * df["b"].mean()) * TRADING_DAYS)
    return beta, alpha


def information_ratio(r: pd.Series, bench: pd.Series) -> tuple[float, float]:
    active = (r - bench).dropna()
    te = float(active.std(ddof=1) * math.sqrt(TRADING_DAYS))
    return te, float(active.mean() * TRADING_DAYS / te) if te > 0 else float("nan")


# ---- statistical confidence in a Sharpe ratio --------------------------------------------------------------
def sharpe_standard_error(r: pd.Series, rf: pd.Series | float | None = None) -> float:
    """Standard error of the (per-period) Sharpe ratio under non-normal returns (Mertens 2002)."""
    ex = _excess(r, rf).dropna()
    n = len(ex)
    sr = ex.mean() / ex.std(ddof=1)
    skew = float(ex.skew())
    kurt = float(ex.kurt()) + 3.0  # pandas gives excess kurtosis
    return math.sqrt(max((1 - skew * sr + (kurt - 1) / 4 * sr**2) / (n - 1), 0.0))


def probabilistic_sharpe_ratio(r: pd.Series, rf=None, sr_benchmark_annual: float = 0.0) -> float:
    """P(true Sharpe > benchmark Sharpe) given sample length, skew and kurtosis (Bailey & Lopez de Prado 2012)."""
    ex = _excess(r, rf).dropna()
    sr = ex.mean() / ex.std(ddof=1)
    se = sharpe_standard_error(r, rf)
    if se == 0:
        return float("nan")
    return _N.cdf((sr - sr_benchmark_annual / math.sqrt(TRADING_DAYS)) / se)


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Expected maximum of n_trials Sharpe estimates under the null of zero skill (per-period units)."""
    if n_trials < 2:
        return 0.0
    a = _N.inv_cdf(1 - 1 / n_trials)
    b = _N.inv_cdf(1 - 1 / (n_trials * math.e))
    return math.sqrt(sharpe_variance) * ((1 - EULER_GAMMA) * a + EULER_GAMMA * b)


def deflated_sharpe_ratio(r: pd.Series, n_trials: int, trial_sharpe_variance: float, rf=None) -> float:
    """PSR against the best Sharpe you'd expect from n_trials of pure luck (Bailey & Lopez de Prado 2014).
    `trial_sharpe_variance` is the variance of per-period Sharpe ratios across the trials."""
    sr0 = expected_max_sharpe(n_trials, trial_sharpe_variance)
    return probabilistic_sharpe_ratio(r, rf, sr_benchmark_annual=sr0 * math.sqrt(TRADING_DAYS))


# ---- report -------------------------------------------------------------------------------------------------
def _f(x) -> float | None:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else round(x, 6)


def summarize(daily: pd.DataFrame) -> dict:
    """Headline statistics for an engine result (`BacktestResult.daily`)."""
    net, gross, rf = daily["net"], daily["gross"], daily["rf"]
    years = len(net) / TRADING_DAYS
    mret = monthly_returns(net)
    var95, cvar95 = var_cvar(net)
    out = {
        "start": str(net.index[0].date()),
        "end": str(net.index[-1].date()),
        "years": _f(years),
        "total_return": _f(total_return(net)),
        "cagr": _f(cagr(net)),
        "ann_vol": _f(annualized_vol(net)),
        "sharpe": _f(sharpe_ratio(net, rf)),
        "sortino": _f(sortino_ratio(net, rf)),
        "max_drawdown": _f(max_drawdown(net)),
        "max_drawdown_days": max_drawdown_duration(net),
        "calmar": _f(calmar_ratio(net)),
        "var_95": _f(var95),
        "cvar_95": _f(cvar95),
        "skew": _f(net.skew()),
        "excess_kurtosis": _f(net.kurt()),
        "hit_rate_monthly": _f((mret > 0).mean()),
        "best_month": _f(mret.max()),
        "worst_month": _f(mret.min()),
        "sharpe_se_annual": _f(sharpe_standard_error(net, rf) * math.sqrt(TRADING_DAYS)),
        "psr_vs_zero": _f(probabilistic_sharpe_ratio(net, rf)),
        "gross_cagr": _f(cagr(gross)),
        "gross_sharpe": _f(sharpe_ratio(gross, rf)),
        "annual_turnover": _f(daily["turnover"].sum() / years),
        "annual_cost_drag": _f((daily["cost"] + daily["borrow"]).sum() / years),
        "avg_long_exposure": _f(daily["long_exposure"].mean()),
        "avg_short_exposure": _f(daily["short_exposure"].mean()),
        "avg_positions": _f(daily["positions"].mean()) if "positions" in daily else None,
    }
    bench = daily["benchmark"]
    if bench.notna().sum() > TRADING_DAYS // 2:
        # benchmark statistics only over the period the benchmark existed
        live = bench.index >= bench.first_valid_index()
        b, n_live, rf_live = bench[live].fillna(0.0), net[live], rf[live]
        beta, alpha = beta_alpha(n_live, b, rf_live)
        te, ir = information_ratio(n_live, b)
        out.update(
            {
                "bench_start": str(b.index[0].date()),
                "bench_cagr": _f(cagr(b)),
                "bench_ann_vol": _f(annualized_vol(b)),
                "bench_sharpe": _f(sharpe_ratio(b, rf_live)),
                "bench_max_drawdown": _f(max_drawdown(b)),
                "beta": _f(beta),
                "alpha_annual": _f(alpha),
                "tracking_error": _f(te),
                "information_ratio": _f(ir),
            }
        )
    return out
