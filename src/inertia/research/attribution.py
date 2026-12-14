# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Factor attribution: regress strategy excess returns on published factors with Newey-West standard errors.

Monthly is the default frequency. Besides being the convention in asset pricing, it sidesteps non-synchronous
closes: a US-listed Japan ETF settles hours after Tokyo closes, so daily regressions on local-market factors
understate betas.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def newey_west_ols(y: np.ndarray, X: np.ndarray, lags: int | None = None) -> dict:
    """OLS with an intercept already in X; HAC (Bartlett kernel) covariance."""
    T, k = X.shape
    if lags is None:
        lags = int(math.floor(4 * (T / 100) ** (2 / 9)))
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    e = y - X @ beta
    Xe = X * e[:, None]
    S = Xe.T @ Xe
    for lag in range(1, lags + 1):
        w = 1 - lag / (lags + 1)
        G = Xe[lag:].T @ Xe[:-lag]
        S += w * (G + G.T)
    cov = xtx_inv @ S @ xtx_inv
    se = np.sqrt(np.diag(cov))
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float((e**2).sum()) / ss_tot if ss_tot > 0 else float("nan")
    return {"coef": beta, "se": se, "t": beta / se, "r2": r2, "lags": lags, "n": T}


def _compound(df: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    return (1 + df).groupby(df.index.to_period("M")).prod() - 1


def factor_attribution(returns: pd.Series, factors: pd.DataFrame, freq: str = "M", lags: int | None = None) -> dict:
    """`factors` must contain RF and any of Mkt-RF, SMB, HML, Mom (decimal daily returns)."""
    if factors is None or factors.empty or "RF" not in factors:
        return {}
    cols = [c for c in ("Mkt-RF", "SMB", "HML", "Mom") if c in factors.columns]
    df = pd.concat([returns.rename("r"), factors[["RF", *cols]]], axis=1, join="inner").dropna()
    if freq == "M":
        df = _compound(df)
        df = df.iloc[1:-1] if len(df) > 3 else df  # drop partial first/last months
        periods = 12
    else:
        periods = 252
    if len(df) < len(cols) + 10:
        return {}
    y = (df["r"] - df["RF"]).to_numpy()
    X = np.column_stack([np.ones(len(df)), df[cols].to_numpy()])
    fit = newey_west_ols(y, X, lags)
    return {
        "frequency": freq,
        "n_obs": fit["n"],
        "nw_lags": fit["lags"],
        "alpha_annual": float(fit["coef"][0] * periods),
        "alpha_t": float(fit["t"][0]),
        "r2": float(fit["r2"]),
        "loadings": {c: {"beta": float(fit["coef"][i + 1]), "t": float(fit["t"][i + 1])} for i, c in enumerate(cols)},
    }
