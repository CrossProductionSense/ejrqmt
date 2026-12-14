# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Data-quality checks run before research, so bad prints are found by a report rather than by a too-good
backtest."""

from __future__ import annotations

import numpy as np
import pandas as pd


def longest_constant_run(series: pd.Series) -> int:
    s = series.dropna()
    if len(s) < 2:
        return 0
    same = (s.diff() == 0).to_numpy()
    best = run = 0
    for x in same:
        run = run + 1 if x else 0
        best = max(best, run)
    return int(best + 1 if best else 0)


def price_quality(
    prices: pd.DataFrame, close: pd.DataFrame | None = None, extreme: float = 0.5, stale_run: int = 5
) -> pd.DataFrame:
    """One row per ticker: coverage within its own life, return outliers, stale prints, non-positive prices."""
    rets = prices.pct_change(fill_method=None)
    calendar = prices.index
    rows = []
    for t in prices.columns:
        s = prices[t]
        valid = s.dropna()
        if valid.empty:
            rows.append({"ticker": t, "n_obs": 0, "issues": "no data"})
            continue
        first, last = valid.index[0], valid.index[-1]
        life = calendar[(calendar >= first) & (calendar <= last)]
        r = rets[t].dropna()
        c = close[t] if close is not None and t in close else s
        run = longest_constant_run(c)
        rec = {
            "ticker": t,
            "first_date": first.date(),
            "last_date": last.date(),
            "n_obs": int(len(valid)),
            "missing_in_life": int(len(life) - len(valid)),
            "max_abs_return": float(r.abs().max()) if len(r) else 0.0,
            "n_extreme_returns": int((r.abs() > extreme).sum()),
            "longest_stale_run": run,
            "nonpositive_prices": int((valid <= 0).sum()),
        }
        issues = []
        if rec["n_extreme_returns"]:
            issues.append(f"{rec['n_extreme_returns']} daily moves > {extreme:.0%}")
        if run >= stale_run:
            issues.append(f"{run} identical closes in a row")
        if rec["nonpositive_prices"]:
            issues.append("non-positive prices")
        if len(life) and rec["missing_in_life"] / len(life) > 0.02:
            issues.append(f"{rec['missing_in_life']} missing days")
        rec["issues"] = "; ".join(issues)
        rows.append(rec)
    return pd.DataFrame(rows)


def membership_coverage(mask: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Per year: member-days and the share of them that have a price (survivorship diagnostics)."""
    priced = prices.reindex(index=mask.index, columns=mask.columns).notna()
    member_days = mask.groupby(mask.index.year).sum().sum(axis=1)
    covered = (mask & priced).groupby(mask.index.year).sum().sum(axis=1)
    avg_members = mask.sum(axis=1).groupby(mask.index.year).mean()
    out = pd.DataFrame({"avg_members": avg_members, "member_days": member_days, "priced_member_days": covered})
    out["coverage"] = np.where(out["member_days"] > 0, out["priced_member_days"] / out["member_days"], np.nan)
    out.index.name = "year"
    return out


def summarize_quality(report: pd.DataFrame) -> dict:
    flagged = report[report["issues"].astype(bool)] if "issues" in report else report.iloc[0:0]
    return {
        "securities": int(len(report)),
        "flagged": int(len(flagged)),
        "total_obs": int(report["n_obs"].sum()),
        "extreme_moves": int(report.get("n_extreme_returns", pd.Series(dtype=int)).fillna(0).sum()),
        "examples": flagged.head(10)[["ticker", "issues"]].to_dict("records"),
    }
