# free signals: https://194-242-56-10.sslip.io/m/gh
"""Tearsheets: PNG charts + a markdown summary for one backtest, and a heatmap for sweeps."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

from inertia.research.engine import BacktestResult  # noqa: E402
from inertia.research.metrics import drawdown_series, monthly_returns  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]
TEXT, TEXT_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
DIVERGING = LinearSegmentedColormap.from_list(
    "neg_pos", ["#a32b2a", "#e34948", "#f4b3b2", "#f0efec", "#9ec5f4", "#2a78d6", "#184f95"]
)
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])


def _style(ax, title: str | None = None) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8.5, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=10.5, color=TEXT, fontweight="bold", pad=8)


def direct_labels(ax, items: list[tuple[str, pd.Timestamp, float]], min_gap_px: float = 13.0) -> None:
    """Label line ends just outside the plot, nudging labels apart so they never overlap."""
    if not items:
        return
    ax.autoscale_view()
    trans = ax.transData
    xs = [mdates.date2num(pd.Timestamp(x)) for _, x, _ in items]
    pts = [trans.transform((x, y)) for x, (_, _, y) in zip(xs, items)]
    order = sorted(range(len(items)), key=lambda i: pts[i][1])
    placed: list[float] = []
    for i in order:
        y = pts[i][1]
        if placed and y < placed[-1] + min_gap_px:
            y = placed[-1] + min_gap_px
        placed.append(y)
        _, y_data = trans.inverted().transform((pts[i][0], y))
        ax.annotate(items[i][0], xy=(xs[i], y_data), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=TEXT_2, annotation_clip=False)


def _pct(x, _pos=None) -> str:
    return f"{x:.0%}"


def tearsheet_figure(series: dict[str, pd.Series], title: str, out: Path) -> Path:
    """series: name -> daily net returns (first entry is the strategy). Three panels, each on its own y-axis."""
    names = list(series)
    fig = plt.figure(figsize=(11, 9.2), facecolor=SURFACE)
    gs = fig.add_gridspec(3, 1, height_ratios=[2.2, 1.2, 1.3], hspace=0.42)
    fig.suptitle(title, x=0.06, y=0.975, ha="left", fontsize=13, color=TEXT, fontweight="bold")

    ax = fig.add_subplot(gs[0])
    _style(ax, "Growth of $1, net of costs (log scale)")
    ends = []
    for i, n in enumerate(names):
        wealth = (1 + series[n].fillna(0)).cumprod()
        ax.plot(wealth.index, wealth.values, color=SERIES[i], linewidth=2 if i == 0 else 1.4, label=n,
                zorder=3 if i == 0 else 2)
        ends.append((f"{n}  {wealth.iloc[-1]:.2f}x", wealth.index[-1], float(wealth.iloc[-1])))
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"${v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.margins(x=0.0)
    direct_labels(ax, ends)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=TEXT_2)

    ax = fig.add_subplot(gs[1])
    _style(ax, "Drawdown from previous peak")
    for i, n in enumerate(names):
        dd = drawdown_series(series[n].fillna(0))
        if i == 0:
            ax.fill_between(dd.index, dd.values, 0, color=SERIES[i], alpha=0.12, linewidth=0)
        ax.plot(dd.index, dd.values, color=SERIES[i], linewidth=1.6 if i == 0 else 1.0, label=n, zorder=3 if i == 0 else 2)
    ax.yaxis.set_major_formatter(FuncFormatter(_pct))
    ax.margins(x=0.0)
    ax.legend(loc="lower left", frameon=False, fontsize=8.5, labelcolor=TEXT_2, ncol=len(names))

    ax = fig.add_subplot(gs[2])
    _style(ax, "Calendar-year return")
    yearly = pd.DataFrame({n: (1 + series[n].fillna(0)).groupby(series[n].index.year).prod() - 1 for n in names})
    x = np.arange(len(yearly))
    width = 0.8 / len(names)
    for i, n in enumerate(names):
        ax.bar(x + (i - (len(names) - 1) / 2) * width, yearly[n].values, width=width * 0.86, color=SERIES[i], label=n)
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    ax.set_xticks(x, [str(y) for y in yearly.index], fontsize=8)
    ax.yaxis.set_major_formatter(FuncFormatter(_pct))
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=TEXT_2, ncol=len(names))

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out


def monthly_heatmap(returns: pd.Series, title: str, out: Path) -> Path:
    m = monthly_returns(returns.fillna(0))
    table = pd.DataFrame({"year": m.index.year, "month": m.index.month, "r": m.values}).pivot(
        index="year", columns="month", values="r"
    )
    lim = float(np.nanpercentile(np.abs(table.values), 97)) or 0.05
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(table) + 1.4), facecolor=SURFACE)
    im = ax.imshow(table.values, cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    ax.set_xticks(range(12), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_yticks(range(len(table)), [str(y) for y in table.index])
    ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 12), minor=True)
    ax.set_yticks(np.arange(-0.5, len(table)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_title(title, loc="left", fontsize=10.5, color=TEXT, fontweight="bold", pad=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, format=FuncFormatter(_pct))
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out


def sweep_heatmap(df: pd.DataFrame, x: str, y: str, value: str, title: str, out: Path) -> Path:
    table = df.pivot_table(index=y, columns=x, values=value, aggfunc="max").sort_index(ascending=False)
    fig, ax = plt.subplots(figsize=(1.0 * len(table.columns) + 2.5, 0.55 * len(table) + 1.4), facecolor=SURFACE)
    lo, hi = float(np.nanmin(table.values)), float(np.nanmax(table.values))
    if lo < 0 < hi:  # values with a sign (information ratio) get a diverging scale centred on zero
        lim = max(abs(lo), abs(hi))
        im = ax.imshow(table.values, cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    else:
        im = ax.imshow(table.values, cmap=SEQUENTIAL, aspect="auto")
    ax.set_xticks(range(len(table.columns)), [str(c) for c in table.columns])
    ax.set_yticks(range(len(table.index)), [str(i) for i in table.index])
    ax.set_xlabel(x, color=TEXT_2, fontsize=9)
    ax.set_ylabel(y, color=TEXT_2, fontsize=9)
    ax.tick_params(colors=TEXT_2, labelsize=8.5, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    vmax = np.nanmax(table.values)
    for (i, j), v in np.ndenumerate(table.values):
        if v == vmax:  # label only the best cell; the colorbar carries the rest
            ax.text(j, i, f"best {v:.2f}", ha="center", va="center", fontsize=9, color="#ffffff", fontweight="bold")
    ax.set_title(title, loc="left", fontsize=10.5, color=TEXT, fontweight="bold", pad=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out


# ---- markdown -------------------------------------------------------------------------------------------------
_ROWS = [
    ("CAGR", "cagr", "pct"),
    ("Annualized volatility", "ann_vol", "pct"),
    ("Sharpe (excess of rf)", "sharpe", "num"),
    ("Sortino", "sortino", "num"),
    ("Max drawdown", "max_drawdown", "pct"),
    ("Longest drawdown (trading days)", "max_drawdown_days", "int"),
    ("Calmar", "calmar", "num"),
    ("1-day VaR 95%", "var_95", "pct"),
    ("1-day CVaR 95%", "cvar_95", "pct"),
    ("Positive months", "hit_rate_monthly", "pct"),
    ("P(Sharpe > 0) (PSR)", "psr_vs_zero", "pct"),
    ("Annual turnover (x NAV)", "annual_turnover", "num"),
    ("Annual cost drag", "annual_cost_drag", "pct"),
    ("Gross Sharpe (before costs)", "gross_sharpe", "num"),
    ("Beta to benchmark", "beta", "num"),
    ("Alpha vs benchmark (annual)", "alpha_annual", "pct"),
    ("Information ratio", "information_ratio", "num"),
]


def _fmt(v, kind: str) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    if kind == "pct":
        return f"{v:.2%}"
    if kind == "int":
        return f"{int(v):,}"
    return f"{v:.2f}"


def write_report(
    result: BacktestResult,
    metrics: dict,
    attribution: dict | None,
    comparisons: dict[str, pd.Series],
    out_dir: Path,
    data_version: str | None = None,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = result.config
    strat_name = "Strategy"
    series = {strat_name: result.daily["net"]}
    for n, s in comparisons.items():
        series[n] = s.reindex(result.daily.index).fillna(0.0)
    tearsheet_figure(series, cfg.name, out_dir / "tearsheet.png")
    monthly_heatmap(result.daily["net"], f"{cfg.name}: monthly net return", out_dir / "monthly_returns.png")

    result.daily.to_csv(out_dir / "daily.csv", float_format="%.8f")
    payload = {"metrics": metrics, "attribution": attribution, "diagnostics": result.diagnostics, "data_version": data_version}
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2, default=str))

    lines = [f"# {cfg.name}", ""]
    lines += [f"Universe `{cfg.universe}`, {metrics['start']} to {metrics['end']} ({metrics['years']:.1f} years), "
              f"data version `{data_version}`.", ""]
    lines += ["![tearsheet](tearsheet.png)", "", "| Metric | Strategy | Benchmark |", "|---|---:|---:|"]
    bench_map = {"cagr": "bench_cagr", "ann_vol": "bench_ann_vol", "sharpe": "bench_sharpe", "max_drawdown": "bench_max_drawdown"}
    for label, key, kind in _ROWS:
        b = metrics.get(bench_map[key]) if key in bench_map else None
        lines.append(f"| {label} | {_fmt(metrics.get(key), kind)} | {_fmt(b, kind) if key in bench_map else ''} |")
    if attribution:
        lines += ["", f"## Factor attribution ({attribution['frequency']}ly, Newey-West t-stats, {attribution['n_obs']} obs)", "",
                  "| | Coefficient | t-stat |", "|---|---:|---:|",
                  f"| Alpha (annualized) | {attribution['alpha_annual']:.2%} | {attribution['alpha_t']:.2f} |"]
        for f, d in attribution["loadings"].items():
            lines.append(f"| {f} | {d['beta']:.2f} | {d['t']:.2f} |")
        lines.append(f"| R² | {attribution['r2']:.2f} | |")
    lines += ["", "## Diagnostics", "", "```json", json.dumps(result.diagnostics, indent=2), "```",
              "", "## Configuration", "", "```yaml", yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False).strip(), "```",
              "", "![monthly](monthly_returns.png)", ""]
    path = out_dir / "report.md"
    path.write_text("\n".join(lines))
    return path
