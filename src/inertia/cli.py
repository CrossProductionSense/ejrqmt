# free signals: https://194-242-56-10.sslip.io/m/gh
"""Command-line interface: `inertia --help`."""

from __future__ import annotations

import json
import logging
import time
from datetime import date
from enum import StrEnum
from pathlib import Path

import pandas as pd
import typer
import yaml

from inertia.config import get_settings

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Point-in-time momentum research platform.")


class Source(StrEnum):
    factors = "factors"
    benchmarks = "benchmarks"
    sp500 = "sp500"
    all = "all"


def _engine():
    from inertia.db.session import init_db, make_engine

    engine = make_engine()
    init_db(engine)
    return engine


def _progress(label: str):
    t0 = time.monotonic()

    def cb(i: int, n: int, rec: dict) -> None:
        if i == n or i % 100 == 0:
            typer.echo(f"  {label}: {i}/{n} tickers ({time.monotonic() - t0:.0f}s) last={rec['ticker']}:{rec['status']}")

    return cb


def _show(title: str, payload: dict) -> None:
    typer.secho(title, bold=True)
    typer.echo(json.dumps(payload, indent=2, default=str))


@app.command("init-db")
def init_db_cmd() -> None:
    """Create tables in the configured database."""
    _engine()
    typer.echo(f"database ready: {get_settings().database_url}")


@app.command()
def ingest(
    source: Source = typer.Argument(Source.all),
    start: str = typer.Option("2005-01-01", help="first date for S&P 500 constituents"),
    benchmark_start: str = typer.Option("1995-01-01", help="first date for benchmark ETFs"),
    refresh: bool = typer.Option(False, help="ignore stored data and rewrite full histories"),
) -> None:
    """Fetch and store market data: Ken French factors, benchmark ETFs, point-in-time S&P 500."""
    from inertia.data import pipeline

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    ctx = pipeline.make_context()
    s, bs = date.fromisoformat(start), date.fromisoformat(benchmark_start)
    jobs = ["factors", "benchmarks", "sp500"] if source == Source.all else [source.value]
    for job in jobs:
        t0 = time.monotonic()
        if job == "factors":
            out = pipeline.ingest_factors(ctx)
        elif job == "benchmarks":
            out = pipeline.ingest_benchmarks(ctx, bs, refresh, progress=_progress(job))
        else:
            out = pipeline.ingest_sp500(ctx, s, refresh, progress=_progress(job))
        _show(f"{job} done in {time.monotonic() - t0:.0f}s ({ctx.session.requests_made} HTTP requests so far)", out)


@app.command()
def synth(
    assets: int = 300,
    start: str = "2008-01-01",
    end: str = "2024-12-31",
    seed: int = 7,
    dispersion: float = typer.Option(0.06, help="annualized cross-sectional std of planted expected returns"),
    persistence: float = typer.Option(0.97, help="monthly AR(1) persistence of expected returns"),
    universe: str = "synthetic",
) -> None:
    """Generate a synthetic market with a known momentum effect and store it as a universe."""
    from inertia.data.pipeline import generate_synthetic
    from inertia.data.synthetic import SyntheticConfig

    cfg = SyntheticConfig(n_assets=assets, start=start, end=end, seed=seed, alpha_dispersion=dispersion,
                          alpha_persistence=persistence)
    out = generate_synthetic(_engine(), cfg, universe)
    typer.echo(f"universe {universe!r}: {out['assets']} assets x {out['days']} days, {out['rows']:,} rows written")


@app.command()
def backtest(
    config: Path = typer.Argument(..., exists=True, help="strategy YAML"),
    save: bool = typer.Option(True, help="store the run in the database"),
    report: bool = typer.Option(True, help="write a tearsheet under reports/<name>/"),
    out: Path | None = typer.Option(None, help="report directory (default reports/<name>)"),
) -> None:
    """Run one backtest from a YAML config."""
    from inertia.research.service import run_and_record
    from inertia.research.spec import load_config

    cfg = load_config(config)
    t0 = time.monotonic()
    report_dir = (out or get_settings().reports_dir / cfg.name) if report else None
    res = run_and_record(_engine(), cfg, save=save, report_dir=report_dir)
    m = res.metrics
    typer.secho(f"{cfg.name}  ({time.monotonic() - t0:.1f}s, run_id={res.run_id}, data={res.data_version})", bold=True)
    rows = [("period", f"{m['start']} .. {m['end']}"), ("CAGR", f"{m['cagr']:.2%}"), ("vol", f"{m['ann_vol']:.2%}"),
            ("Sharpe", f"{m['sharpe']:.2f}"), ("Sortino", f"{m['sortino']:.2f}"), ("max drawdown", f"{m['max_drawdown']:.2%}"),
            ("turnover/yr", f"{m['annual_turnover']:.1f}x"), ("cost drag/yr", f"{m['annual_cost_drag']:.2%}"),
            ("PSR(SR>0)", f"{m['psr_vs_zero']:.1%}")]
    if m.get("bench_sharpe") is not None:
        rows += [("benchmark CAGR / Sharpe", f"{m['bench_cagr']:.2%} / {m['bench_sharpe']:.2f}"),
                 ("beta / alpha", f"{m['beta']:.2f} / {m['alpha_annual']:.2%}"), ("information ratio", f"{m['information_ratio']:.2f}")]
    if res.attribution:
        a = res.attribution
        loads = ", ".join(f"{k} {v['beta']:.2f} (t={v['t']:.1f})" for k, v in a["loadings"].items())
        rows += [("factor alpha", f"{a['alpha_annual']:.2%} (t={a['alpha_t']:.2f})"), ("loadings", loads)]
    for k, v in rows:
        typer.echo(f"  {k:<26}{v}")
    if res.report:
        typer.echo(f"  report: {res.report}")


@app.command()
def sweep(
    config: Path = typer.Argument(..., exists=True),
    grid: Path = typer.Option(..., exists=True, help="YAML mapping of dotted config paths to value lists"),
    workers: int | None = typer.Option(None),
    out: Path | None = typer.Option(None, help="directory for results.csv and heatmap"),
) -> None:
    """Run a parameter grid in parallel and report deflated Sharpe ratios."""
    from inertia.research.loader import load_market_data
    from inertia.research.report import sweep_heatmap
    from inertia.research.spec import load_config
    from inertia.research.sweep import run_sweep

    cfg = load_config(config)
    spec = yaml.safe_load(grid.read_text())
    data = load_market_data(_engine(), cfg.universe, cfg.benchmark, cfg.factor_dataset)
    t0 = time.monotonic()
    df = run_sweep(data, cfg, spec["grid"], workers)
    typer.secho(f"{len(df)} configurations in {time.monotonic() - t0:.1f}s. Tested series: {df.attrs['tested_on']}. "
                f"Best Sharpe expected from luck alone across {df.attrs['n_trials']} trials: "
                f"{df.attrs['expected_max_sharpe_under_null']:.2f}", bold=True)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        typer.echo(df.round(3).to_string(index=False))
    out = out or get_settings().reports_dir / f"{cfg.name}_sweep"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "results.csv", index=False)
    if "heatmap" in spec:
        h = spec["heatmap"]
        sweep_heatmap(df, h["x"], h["y"], h.get("value", "sharpe"), h.get("title", f"{cfg.name}: Sharpe by parameters"),
                      out / "heatmap.png")
    typer.echo(f"results: {out}")


@app.command()
def audit(config: Path = typer.Argument(..., exists=True), cutoffs: int = 4) -> None:
    """Look-ahead audit: corrupt all data after random cutoffs and verify earlier decisions do not change."""
    from inertia.research.engine import lookahead_audit
    from inertia.research.loader import load_market_data
    from inertia.research.spec import load_config

    cfg = load_config(config)
    data = load_market_data(_engine(), cfg.universe, cfg.benchmark, cfg.factor_dataset)
    table = lookahead_audit(data, cfg, n_cutoffs=cutoffs)
    typer.echo(table.to_string(index=False))
    if not table["passed"].all():
        raise typer.Exit(1)
    typer.secho("PASS: no decision depends on data after its date", fg=typer.colors.GREEN)


@app.command()
def quality(universe: str, show: int = 15) -> None:
    """Data-quality and survivorship-coverage report for a universe."""
    from inertia.data.quality import membership_coverage, price_quality, summarize_quality
    from inertia.db import repository as repo

    engine = _engine()
    panels = repo.load_prices(engine, universe=universe, fields=("adj_close", "close"))
    if panels["adj_close"].empty:
        raise typer.BadParameter(f"no prices for universe {universe!r}")
    report = price_quality(panels["adj_close"], panels["close"])
    _show(f"{universe}: price checks", summarize_quality(report))
    flagged = report[report["issues"].astype(bool)].head(show)
    if len(flagged):
        typer.echo(flagged[["ticker", "first_date", "last_date", "max_abs_return", "issues"]].to_string(index=False))
    reference = f"{universe}_reference"
    if reference in {u["universe"] for u in repo.list_universes(engine)}:
        ref_members = repo.load_membership(engine, reference)
        tickers = sorted(set(ref_members["ticker"]))  # include members with no prices at all
        ref_prices = repo.load_prices(engine, universe=reference, fields=("adj_close",))["adj_close"]
        ref_prices = ref_prices.reindex(columns=tickers)
        mask = repo.membership_mask(ref_members, ref_prices.index, tickers)
        usable = repo.membership_mask(repo.load_membership(engine, universe), ref_prices.index, tickers)
        cov = membership_coverage(mask, ref_prices.where(usable))
        title = f"coverage of the true index by year: member-days of {reference} with usable prices"
    else:
        mask = repo.membership_mask(repo.load_membership(engine, universe), panels["adj_close"].index, panels["adj_close"].columns)
        cov = membership_coverage(mask, panels["adj_close"])
        title = "membership coverage by year (share of member-days with a price)"
    typer.secho(f"\n{title}", bold=True)
    typer.echo(cov.round(3).to_string())


@app.command()
def regions(out: Path | None = typer.Option(None, help="directory for regions.csv and the chart")) -> None:
    """Compare the published momentum premium across regions (US, Europe, Japan, APAC, Developed ex US, EM)."""
    from inertia.research.regions import load_region_momentum, region_figure, region_table

    mom = load_region_momentum(_engine())
    if mom.empty:
        raise typer.BadParameter("no regional factor data; run `inertia ingest factors` first")
    table = region_table(mom)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        typer.echo(table.round(3).to_string())
    out = out or get_settings().reports_dir / "regions"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "regions.csv")
    region_figure(mom, out / "momentum_by_region.png")
    typer.echo(f"results: {out}")


@app.command()
def stats() -> None:
    """Row counts, data fingerprint and recent ingestion runs."""
    from inertia.db import repository as repo

    engine = _engine()
    _show("tables", repo.table_counts(engine))
    typer.echo(f"data version: {repo.data_version(engine)}")
    for u in repo.list_universes(engine):
        typer.echo(f"  universe {u['universe']:<12} ever={u['securities_ever']:<5} current={u['current_members']}")
    for r in repo.recent_ingestions(engine, 8):
        typer.echo(f"  [{r['id']}] {r['job']:<20} {r['status']:<8} rows={r['rows_written']:<9} {r['started_at']}")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000, reload: bool = False) -> None:
    """Start the REST API (OpenAPI docs at /docs)."""
    import uvicorn

    uvicorn.run("inertia.api.app:create_app", factory=True, host=host, port=port, reload=reload)


if __name__ == "__main__":  # pragma: no cover
    app()
