# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Run-and-record workflow shared by the CLI and the API."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sqlalchemy import Engine

from inertia import __version__
from inertia.db import repository as repo
from inertia.research.attribution import factor_attribution
from inertia.research.engine import BacktestResult, MarketData, run_backtest
from inertia.research.loader import load_market_data
from inertia.research.metrics import summarize
from inertia.research.report import write_report
from inertia.research.spec import BacktestConfig


@dataclass
class RunOutcome:
    result: BacktestResult
    metrics: dict
    attribution: dict
    run_id: int | None
    data_version: str
    report: Path | None = None


def equal_weight_baseline(data: MarketData, cfg: BacktestConfig) -> pd.Series:
    """Same universe, same rebalance dates and costs, but hold every eligible name: isolates the value added by
    the signal from the value of simply owning the universe."""
    base = cfg.with_overrides(
        {"signal.kind": "constant", "portfolio.selection": "all", "portfolio.short_quantile": 0.0, "portfolio.max_weight": None}
    )
    return run_backtest(data, base).daily["net"]


def run_and_record(
    engine: Engine,
    cfg: BacktestConfig,
    data: MarketData | None = None,
    save: bool = True,
    report_dir: Path | None = None,
) -> RunOutcome:
    data = data or load_market_data(engine, cfg.universe, cfg.benchmark, cfg.factor_dataset)
    result = run_backtest(data, cfg)
    metrics = summarize(result.daily)
    attribution = factor_attribution(result.daily["net"], data.factors) if data.factors is not None else {}
    version = repo.data_version(engine)
    run_id = None
    if save:
        run_id = repo.save_backtest(
            engine,
            name=cfg.name,
            config=cfg.model_dump(mode="json"),
            config_hash=cfg.config_hash(),
            data_version_=version,
            code_version=__version__,
            metrics={**metrics, "attribution": attribution, "diagnostics": result.diagnostics},
            daily=result.daily,
            weights=result.weights,
        )
    report = None
    if report_dir is not None:
        comparisons: dict[str, pd.Series] = {}
        if cfg.portfolio.selection != "all" or cfg.signal.kind != "constant":
            comparisons["Equal-weight universe"] = equal_weight_baseline(data, cfg)
        if data.benchmark is not None and cfg.benchmark:
            comparisons[cfg.benchmark] = data.benchmark
        report = write_report(result, metrics, attribution, comparisons, report_dir, version)
    return RunOutcome(result, metrics, attribution, run_id, version, report)
