"""How does the momentum premium differ across regions?

Uses the published long/short momentum factor (winners minus losers, value-weighted, monthly) for the US,
North America, Europe, Japan, Asia Pacific ex Japan, Developed ex US and Emerging Markets, all evaluated over a
common sample so the numbers are comparable.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402
from sqlalchemy import Engine  # noqa: E402

from inertia.db import repository as repo  # noqa: E402
from inertia.research.metrics import cagr, max_drawdown  # noqa: E402
from inertia.research.report import GRID, SURFACE, TEXT, TEXT_2, _style, direct_labels  # noqa: E402

REGIONS = {
    "us_monthly": "United States",
    "north_america_monthly": "North America",
    "europe_monthly": "Europe",
    "japan_monthly": "Japan",
    "asia_pacific_ex_japan_monthly": "Asia Pacific ex Japan",
    "developed_ex_us_monthly": "Developed ex US",
    "emerging_monthly": "Emerging Markets",
}
# fixed categorical order (validated palette), one hue per region, never reassigned
REGION_COLORS = {
    "United States": "#2a78d6",
    "North America": "#eb6834",
    "Europe": "#1baf7a",
    "Japan": "#eda100",
    "Asia Pacific ex Japan": "#e87ba4",
    "Developed ex US": "#008300",
    "Emerging Markets": "#6250d6",
}


def load_region_momentum(engine: Engine) -> pd.DataFrame:
    cols = {}
    for dataset, label in REGIONS.items():
        f = repo.load_factors(engine, dataset)
        if not f.empty and "Mom" in f:
            cols[label] = f["Mom"]
    return pd.DataFrame(cols).sort_index()


def region_table(mom: pd.DataFrame, common: bool = True) -> pd.DataFrame:
    """Per region statistics of the monthly momentum factor return."""
    if common:
        start = max(mom[c].first_valid_index() for c in mom)
        end = min(mom[c].last_valid_index() for c in mom)
        mom = mom.loc[start:end]
    us = mom.get("United States")
    rows = []
    for c in mom:
        r = mom[c].dropna()
        mean, sd = r.mean(), r.std(ddof=1)
        crash = r.loc["2009-03":"2009-05"]
        recent = r.loc[r.index[-1] - pd.DateOffset(years=5) :]
        rows.append(
            {
                "region": c,
                "first_month": r.index[0].strftime("%Y-%m"),
                "last_month": r.index[-1].strftime("%Y-%m"),
                "months": len(r),
                "mean_annual": mean * 12,
                "vol_annual": sd * math.sqrt(12),
                "sharpe": mean / sd * math.sqrt(12) if sd > 0 else np.nan,
                "t_stat": mean / (sd / math.sqrt(len(r))) if sd > 0 else np.nan,
                "max_drawdown": max_drawdown(r),
                "worst_month": r.min(),
                "skew": r.skew(),
                "crash_mar_may_2009": float((1 + crash).prod() - 1) if len(crash) else np.nan,
                "cagr_last_5y": cagr(recent, periods=12),
                "corr_with_us": float(r.corr(us)) if us is not None and c != "United States" else 1.0,
            }
        )
    return pd.DataFrame(rows).set_index("region")


def region_figure(mom: pd.DataFrame, out: Path) -> Path:
    start = max(mom[c].first_valid_index() for c in mom)
    end = min(mom[c].last_valid_index() for c in mom)
    sample = mom.loc[start:end]
    fig, ax = plt.subplots(figsize=(11, 5.8), facecolor=SURFACE)
    _style(ax, f"Momentum factor (winners minus losers), growth of $1, {start:%b %Y} to {end:%b %Y}")
    ends = []
    for c in sample:
        wealth = (1 + sample[c].fillna(0)).cumprod()
        ax.plot(wealth.index, wealth.values, color=REGION_COLORS.get(c, TEXT_2), linewidth=1.8, label=c)
        ends.append((f"{c}  {wealth.iloc[-1]:.1f}x", wealth.index[-1], float(wealth.iloc[-1])))
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"${v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.axhline(1.0, color=GRID, linewidth=1)
    ax.margins(x=0.0)
    direct_labels(ax, ends)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=TEXT, ncol=2)
    fig.text(0.06, 0.005, "Source: Kenneth R. French Data Library, monthly momentum factors. Long/short, before costs.",
             fontsize=7.5, color=TEXT_2)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out
