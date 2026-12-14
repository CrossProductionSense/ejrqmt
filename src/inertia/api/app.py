# free signals: https://194-242-56-10.sslip.io/m/gh
"""REST API over the research database.

Run with:  uvicorn inertia.api.app:create_app --factory   (or `inertia serve`)
"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel
from sqlalchemy import Engine

from inertia import __version__
from inertia.data.quality import membership_coverage, price_quality, summarize_quality
from inertia.db import repository as repo
from inertia.db.session import init_db, make_engine
from inertia.research.engine import lookahead_audit
from inertia.research.loader import MarketDataCache
from inertia.research.service import run_and_record
from inertia.research.spec import BacktestConfig

DESCRIPTION = """
Point-in-time equity data in SQL, momentum backtests with transaction costs, and risk analytics.

* **Data**: securities, as-traded prices with a total-return index, corporate actions, factor returns,
  point-in-time universe membership.
* **Research**: submit a strategy config to `POST /backtests`; results are stored with the config hash and the
  data fingerprint they were produced from.
"""


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    if df.empty:
        return []
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d")
    out = out.astype(object).where(pd.notna(out), None)
    return out.to_dict("records")


class BacktestSummary(BaseModel):
    run_id: int | None
    name: str
    config_hash: str
    data_version: str
    metrics: dict[str, Any]
    attribution: dict[str, Any]
    diagnostics: dict[str, Any]


def create_app(engine: Engine | None = None) -> FastAPI:
    engine = engine or make_engine()
    init_db(engine)
    cache = MarketDataCache(engine)
    app = FastAPI(title="inertia", version=__version__, description=DESCRIPTION)
    app.state.engine = engine

    def eng(request: Request) -> Engine:
        return request.app.state.engine

    # ---- system --------------------------------------------------------------------------------------------
    @app.get("/health", tags=["system"])
    def health(request: Request) -> dict:
        counts = repo.table_counts(eng(request))
        return {"status": "ok", "version": __version__, "latest_price_date": counts["latest_price_date"]}

    @app.get("/stats", tags=["system"])
    def stats(request: Request) -> dict:
        e = eng(request)
        return {"tables": repo.table_counts(e), "data_version": repo.data_version(e), "ingestions": repo.recent_ingestions(e, 10)}

    # ---- reference data ------------------------------------------------------------------------------------
    @app.get("/universes", tags=["data"])
    def universes(request: Request) -> list[dict]:
        return repo.list_universes(eng(request))

    @app.get("/universes/{name}/members", tags=["data"])
    def universe_members(request: Request, name: str, as_of: date = Query(default_factory=date.today)) -> dict:
        members = repo.members_as_of(eng(request), name, as_of)
        if not members and name not in {u["universe"] for u in repo.list_universes(eng(request))}:
            raise HTTPException(404, f"unknown universe {name!r}")
        return {"universe": name, "as_of": as_of, "count": len(members), "tickers": members}

    @app.get("/securities", tags=["data"])
    def securities(
        request: Request, universe: str | None = None, limit: int = Query(100, le=1000), offset: int = Query(0, ge=0)
    ) -> list[dict]:
        return repo.list_securities(eng(request), universe, limit, offset)

    @app.get("/securities/{ticker}", tags=["data"])
    def security(request: Request, ticker: str) -> dict:
        sec = repo.get_security(eng(request), ticker.upper())
        if sec is None:
            raise HTTPException(404, f"unknown ticker {ticker!r}")
        sec["corporate_actions"] = _records(repo.load_actions(eng(request), ticker.upper()))
        return sec

    @app.get("/prices/{ticker}", tags=["data"])
    def prices(request: Request, ticker: str, start: date | None = None, end: date | None = None) -> dict:
        df = repo.price_history(eng(request), ticker.upper(), start, end)
        if df.empty and repo.get_security(eng(request), ticker.upper()) is None:
            raise HTTPException(404, f"unknown ticker {ticker!r}")
        return {"ticker": ticker.upper(), "rows": len(df), "prices": _records(df)}

    @app.get("/factors/{dataset}", tags=["data"])
    def factors(request: Request, dataset: str, start: date | None = None, end: date | None = None) -> dict:
        df = repo.load_factors(eng(request), dataset, start, end)
        if df.empty:
            raise HTTPException(404, f"no factor data for {dataset!r}")
        return {"dataset": dataset, "factors": list(df.columns), "rows": _records(df.reset_index())}

    @app.get("/quality/{universe}", tags=["data"])
    def quality(request: Request, universe: str) -> dict:
        e = eng(request)
        panels = repo.load_prices(e, universe=universe, fields=("adj_close", "close"))
        if panels["adj_close"].empty:
            raise HTTPException(404, f"no prices for universe {universe!r}")
        report = price_quality(panels["adj_close"], panels["close"])
        mask = repo.membership_mask(repo.load_membership(e, universe), panels["adj_close"].index, panels["adj_close"].columns)
        coverage = membership_coverage(mask, panels["adj_close"]).reset_index()
        return {"summary": summarize_quality(report), "coverage_by_year": _records(coverage)}

    # ---- research ------------------------------------------------------------------------------------------
    @app.post("/backtests", tags=["research"], response_model=BacktestSummary)
    def create_backtest(request: Request, cfg: BacktestConfig, save: bool = True) -> BacktestSummary:
        try:
            data = cache.get(cfg)
            out = run_and_record(eng(request), cfg, data=data, save=save)
        except (LookupError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc
        return BacktestSummary(
            run_id=out.run_id,
            name=cfg.name,
            config_hash=cfg.config_hash(),
            data_version=out.data_version,
            metrics=out.metrics,
            attribution=out.attribution,
            diagnostics=out.result.diagnostics,
        )

    @app.post("/backtests/audit", tags=["research"])
    def audit(request: Request, cfg: BacktestConfig, cutoffs: int = Query(3, ge=1, le=10)) -> dict:
        try:
            table = lookahead_audit(cache.get(cfg), cfg, n_cutoffs=cutoffs)
        except (LookupError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"passed": bool(table["passed"].all()), "checks": _records(table)}

    @app.get("/backtests", tags=["research"])
    def backtests(request: Request, limit: int = Query(50, le=500)) -> list[dict]:
        rows = repo.list_backtests(eng(request), limit)
        keys = ("sharpe", "cagr", "ann_vol", "max_drawdown")
        return [{**{k: v for k, v in r.items() if k != "metrics"}, **{k: (r["metrics"] or {}).get(k) for k in keys}} for r in rows]

    @app.get("/backtests/{run_id}", tags=["research"])
    def backtest(request: Request, run_id: int) -> dict:
        run = repo.get_backtest(eng(request), run_id)
        if run is None:
            raise HTTPException(404, f"no backtest {run_id}")
        return run

    @app.get("/backtests/{run_id}/returns", tags=["research"])
    def backtest_returns(request: Request, run_id: int) -> dict:
        df = repo.backtest_daily(eng(request), run_id)
        if df.empty:
            raise HTTPException(404, f"no backtest {run_id}")
        df["wealth"] = (1 + df["net_return"]).cumprod()
        return {"run_id": run_id, "rows": _records(df.replace([np.inf, -np.inf], np.nan))}

    @app.get("/backtests/{run_id}/weights", tags=["research"])
    def backtest_weights(request: Request, run_id: int, as_of: date | None = None) -> dict:
        d, weights = repo.backtest_weights(eng(request), run_id, as_of)
        if d is None:
            raise HTTPException(404, f"no weights for backtest {run_id} on or before {as_of}")
        return {"run_id": run_id, "trade_date": d, "n": len(weights), "weights": weights}

    return app
