"""Ingestion jobs: fetch -> verify -> parse -> upsert, with an audit row in `ingestion_runs` for every job.

Every job is idempotent and safe to schedule (cron, Airflow, a Kubernetes CronJob):

* the price source is synced by manifest: a file is downloaded only when its published hash changed, and the
  download is verified against that hash before it replaces the local copy;
* per ticker, the new history is compared with what is stored. If the overlapping as-traded closes match, only
  the new days are appended and the total-return index continues from its last stored value; if they differ (the
  vendor restated history), that ticker is rewritten in full.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import pandas as pd
from sqlalchemy import Engine

from inertia.config import Settings, get_settings
from inertia.data import french, wikipedia
from inertia.data.adjustments import PriceHistory, total_return_index
from inertia.data.defeatbeta import DefeatBetaSource
from inertia.data.http import PoliteSession, RawCache, cached_get
from inertia.data.synthetic import SyntheticConfig, generate_market
from inertia.data.universes import BENCHMARKS
from inertia.db import repository as repo
from inertia.db.session import init_db, make_engine

log = logging.getLogger(__name__)

MIN_INTERVAL_COVERAGE = 0.8
MIN_MEDIAN_DOLLAR_VOLUME = 1e6  # an S&P 500 member trades far more; this catches ticker collisions
OVERLAP_ROWS = 10


@dataclass
class IngestContext:
    engine: Engine
    settings: Settings
    session: PoliteSession
    cache: RawCache
    prices: DefeatBetaSource
    _synced: bool = False

    def sync_prices(self) -> dict:
        if self._synced:
            return {"files": "already synced in this run"}
        out = self.prices.sync()
        self._synced = True
        return out


def make_context(engine: Engine | None = None, settings: Settings | None = None) -> IngestContext:
    settings = settings or get_settings()
    engine = engine or make_engine(settings.database_url)
    init_db(engine)
    session = PoliteSession(settings.user_agent, min_interval=settings.http_min_interval)
    return IngestContext(
        engine=engine,
        settings=settings,
        session=session,
        cache=RawCache(settings.cache_dir, settings.cache_ttl_hours),
        prices=DefeatBetaSource(session, settings.cache_dir / "defeatbeta"),
    )


class _Job:
    """Records start, finish, status, row count and details of one ingestion job."""

    def __init__(self, engine: Engine, name: str):
        self.engine, self.name = engine, name

    def __enter__(self):
        self.id = repo.start_ingestion(self.engine, self.name)
        self.rows, self.details, self.status = 0, {}, "success"
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is not None:
            self.status = "failed"
            self.details["error"] = f"{exc_type.__name__}: {exc}"
        repo.finish_ingestion(self.engine, self.id, self.status, self.rows, _jsonable(self.details))
        return False


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple | set):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, date | datetime | pd.Timestamp):
        return str(obj)
    return obj


# ----------------------------------------------------------------------------------------------------------------
# prices
# ----------------------------------------------------------------------------------------------------------------
def store_history(engine: Engine, security_id: int, hist: PriceHistory, refresh: bool = False) -> dict:
    """Write one ticker's history: full load, incremental append, or full restatement."""
    ticker = hist.ticker
    tail = pd.DataFrame() if refresh else repo.price_tail(engine, security_id, OVERLAP_ROWS)
    if tail.empty:
        if refresh:
            repo.delete_prices(engine, security_id)
        n = repo.upsert_prices(engine, security_id, hist.prices)
        repo.upsert_actions(engine, security_id, hist.actions)
        return {"ticker": ticker, "status": "full", "rows": n}

    common = tail.index.intersection(hist.prices.index)
    matches = len(common) > 0 and bool(
        (np.abs(hist.prices.loc[common, "close"] / tail.loc[common, "close"] - 1) <= 1e-4).all()
    )
    if not matches:
        repo.delete_prices(engine, security_id)
        n = repo.upsert_prices(engine, security_id, hist.prices)
        repo.upsert_actions(engine, security_id, hist.actions)
        return {"ticker": ticker, "status": "restated", "rows": n}

    last = tail.index[-1]
    new = hist.prices[hist.prices.index > last].copy()
    if new.empty:
        return {"ticker": ticker, "status": "unchanged", "rows": 0}
    acts = hist.actions[pd.to_datetime(hist.actions["date"]) > last] if len(hist.actions) else hist.actions
    divs = acts[acts["action_type"] == "dividend"].set_index("date")["value"] if len(acts) else pd.Series(dtype=float)
    spl = acts[acts["action_type"] == "split"].set_index("date")["value"] if len(acts) else pd.Series(dtype=float)
    divs.index, spl.index = pd.to_datetime(divs.index), pd.to_datetime(spl.index)
    new["adj_close"] = total_return_index(
        new["close"], divs, spl, base=float(tail["adj_close"].iloc[-1]), prev_close=float(tail["close"].iloc[-1])
    )
    n = repo.upsert_prices(engine, security_id, new)
    repo.upsert_actions(engine, security_id, acts)
    return {"ticker": ticker, "status": "appended", "rows": n}


def ingest_prices(
    ctx: IngestContext, records: list[dict], start: date, refresh: bool = False, progress=None
) -> tuple[list[dict], dict]:
    """Upsert security master records, then load and store each ticker's history from the price source."""
    sync = ctx.sync_prices()
    tickers = [r["ticker"] for r in records]
    histories = ctx.prices.histories(tickers, start)
    profiles = ctx.prices.profiles(tickers)
    for r in records:  # fill sector/industry from the vendor profile when the record has none
        if r["ticker"] in profiles.index:
            p = profiles.loc[r["ticker"]]
            r.setdefault("sector", p["sector"] if pd.notna(p["sector"]) else None)
            r.setdefault("industry", p["industry"] if pd.notna(p["industry"]) else None)
    ids = repo.upsert_securities(ctx.engine, records)
    results = []
    for i, t in enumerate(tickers, 1):
        hist = histories.get(t)
        if hist is None:
            results.append({"ticker": t, "status": "not_in_source", "rows": 0})
        else:
            try:
                results.append(store_history(ctx.engine, ids[t], hist, refresh))
            except Exception as exc:  # one bad ticker must not stop the job
                log.warning("%s: %s", t, exc)
                results.append({"ticker": t, "status": "error", "rows": 0, "error": str(exc)[:200]})
        if progress:
            progress(i, len(tickers), results[-1])
    return results, sync


def _summarize_results(results: list[dict]) -> dict:
    status = Counter(r["status"] for r in results)
    return {
        "tickers": len(results),
        "status": dict(status),
        "rows": int(sum(r["rows"] for r in results)),
        "not_in_source": sorted(r["ticker"] for r in results if r["status"] == "not_in_source"),
        "errors": [r for r in results if r["status"] == "error"][:20],
    }


def _open_ended_membership(engine: Engine, universe: str, tickers: list[str]) -> int:
    close = repo.load_prices(engine, tickers=tickers, fields=("close",))["close"]
    ids = repo.security_ids(engine, tickers)
    rows = [
        {"security_id": ids[t], "start_date": close[t].first_valid_index(), "end_date": None}
        for t in close.columns
        if close[t].notna().any()
    ]
    return repo.replace_membership(engine, universe, rows)


# ----------------------------------------------------------------------------------------------------------------
# jobs
# ----------------------------------------------------------------------------------------------------------------
def ingest_factors(ctx: IngestContext, datasets=None) -> dict:
    datasets = list(datasets or french.DATASETS)
    with _Job(ctx.engine, "factors") as job:
        for name in datasets:
            df = french.fetch_dataset(name, ctx.session, ctx.cache)
            job.rows += repo.upsert_factors(ctx.engine, name, df)
            job.details[name] = {"first": df.index[0].date(), "last": df.index[-1].date(), "factors": list(df.columns)}
        return {"rows": job.rows, **job.details}


def ingest_benchmarks(ctx: IngestContext, start: date = date(1995, 1, 1), refresh=False, progress=None) -> dict:
    with _Job(ctx.engine, "benchmarks") as job:
        records = [{"ticker": t, "name": n, "asset_type": "etf", "currency": "USD", "source": "defeatbeta"}
                   for t, n in BENCHMARKS.items()]
        results, sync = ingest_prices(ctx, records, start, refresh, progress)
        job.rows = sum(r["rows"] for r in results)
        job.details = {"sync": sync, **_summarize_results(results)}
        _open_ended_membership(ctx.engine, "benchmarks", list(BENCHMARKS))
        return job.details


def interval_checks(
    close: pd.DataFrame, volume: pd.DataFrame, intervals: pd.DataFrame, calendar: pd.DatetimeIndex, start: date
) -> pd.DataFrame:
    """For each membership interval (clipped to the study window): share of trading days with a price, and median
    as-traded dollar volume. Low coverage means the source lost the company; implausibly low dollar volume means
    the ticker now belongs to a different (much smaller) security."""
    cov, dv = [], []
    for r in intervals.itertuples(index=False):
        lo = max(pd.Timestamp(start), r.start_date) if pd.notna(r.start_date) else pd.Timestamp(start)
        hi = r.end_date if pd.notna(r.end_date) else calendar[-1] + pd.Timedelta(days=1)
        days = calendar[(calendar >= lo) & (calendar < hi)]
        if len(days) == 0 or r.ticker not in close.columns:
            cov.append(np.nan if len(days) == 0 else 0.0)
            dv.append(np.nan)
            continue
        c = close[r.ticker].reindex(days)
        cov.append(float(c.notna().mean()))
        dv.append(float((c * volume[r.ticker].reindex(days)).median()))
    return pd.DataFrame({"coverage": cov, "median_dollar_volume": dv}, index=intervals.index)


def ingest_sp500(ctx: IngestContext, start: date = date(2005, 1, 1), refresh=False, progress=None) -> dict:
    """Point-in-time S&P 500.

    1. scrape the constituent list and the change log from Wikipedia and rebuild membership intervals;
    2. load prices for every ticker whose membership overlaps the study window;
    3. keep an interval only if prices cover >= 80% of its trading days. This drops companies the price source no
       longer carries (mostly acquired or bankrupt names: the survivorship gap) and tickers later reused by a
       different company, whose prices would not line up with the membership dates.
    """
    with _Job(ctx.engine, "sp500") as job:
        cons_html = cached_get(ctx.session, ctx.cache, "wikipedia", wikipedia.CONSTITUENTS_URL).decode("utf-8")
        hist_html = cached_get(ctx.session, ctx.cache, "wikipedia", wikipedia.CHANGES_URL).decode("utf-8")
        constituents = wikipedia.parse_constituents(cons_html)
        changes = wikipedia.parse_changes(hist_html)
        build = wikipedia.build_membership(constituents, changes)
        iv = build.intervals
        iv = iv[iv["end_date"].isna() | (iv["end_date"] > pd.Timestamp(start))].reset_index(drop=True)

        meta = constituents.set_index("ticker")
        records = []
        for t in sorted(iv["ticker"].unique()):
            rec = {"ticker": t, "asset_type": "equity", "country": "United States", "region": "US",
                   "currency": "USD", "source": "defeatbeta", "name": iv.loc[iv["ticker"] == t, "name"].iloc[0]}
            if t in meta.index:
                rec.update({"name": meta.at[t, "name"], "sector": meta.at[t, "sector"], "industry": meta.at[t, "industry"]})
            records.append(rec)
        results, sync = ingest_prices(ctx, records, start, refresh, progress)
        job.rows = sum(r["rows"] for r in results)

        panels = repo.load_prices(ctx.engine, tickers=[r["ticker"] for r in records], start=start, fields=("close", "volume"))
        calendar = repo.load_prices(ctx.engine, tickers=["SPY"], start=start, fields=("close",))["close"].index
        if len(calendar) == 0:
            calendar = panels["close"].index
        iv = iv.join(interval_checks(panels["close"], panels["volume"], iv, calendar, start))
        iv["reason"] = np.select(
            [iv["coverage"].fillna(0) < MIN_INTERVAL_COVERAGE, iv["median_dollar_volume"].fillna(0) < MIN_MEDIAN_DOLLAR_VOLUME],
            ["no prices in source", "ticker collision (implausible liquidity)"],
            default="kept",
        )
        keep = iv[iv["reason"] == "kept"]
        ids = repo.security_ids(ctx.engine)

        def rows_for(frame: pd.DataFrame) -> list[dict]:
            return [
                {"security_id": ids[r.ticker], "start_date": r.start_date if pd.notna(r.start_date) else None,
                 "end_date": r.end_date if pd.notna(r.end_date) else None}
                for r in frame.itertuples(index=False)
            ]

        repo.replace_membership(ctx.engine, "sp500", rows_for(keep))
        # the unfiltered index, for measuring how much of it the price source covers
        repo.replace_membership(ctx.engine, "sp500_reference", rows_for(iv))

        removed = iv[iv["end_date"].notna()]
        hists_meta = {t: h for t, h in (ctx.prices.last_meta or {}).items() if h.get("unrestated_splits")}
        job.details = {
            "sync": sync,
            **_summarize_results(results),
            "constituents_now": int(len(constituents)),
            "change_rows": int(len(changes)),
            "changes_per_year": {int(k): int(v) for k, v in build.changes_per_year.items()},
            "intervals_in_window": int(len(iv)),
            "intervals_kept": int(len(keep)),
            "removed_member_intervals": int(len(removed)),
            "removed_member_intervals_kept": int((removed["reason"] == "kept").sum()),
            "dropped_by_reason": iv.loc[iv["reason"] != "kept", "reason"].value_counts().to_dict(),
            "ticker_collisions": sorted(iv.loc[iv["reason"].str.startswith("ticker"), "ticker"]),
            "splits_vendor_had_not_restated": hists_meta,
            "unresolved_tickers": build.unresolved,
            "inconsistent_tickers": build.inconsistent,
        }
        if job.details["status"].get("error"):
            job.status = "partial"
        return job.details


def generate_synthetic(engine: Engine, cfg: SyntheticConfig | None = None, universe: str = "synthetic") -> dict:
    cfg = cfg or SyntheticConfig()
    init_db(engine)
    with _Job(engine, f"synthetic:{universe}") as job:
        m = generate_market(cfg)
        records = [
            {"ticker": r.ticker, "name": r.name, "sector": r.sector, "asset_type": "synthetic", "source": "synthetic",
             "currency": "USD", "region": "SYN"}
            for r in m.securities.itertuples(index=False)
        ]
        ids = repo.upsert_securities(engine, records)
        for t, sid in ids.items():
            px = m.prices[t].dropna()
            frame = pd.DataFrame({"open": px, "high": px, "low": px, "close": px, "adj_close": px,
                                  "volume": m.volume[t].reindex(px.index)})
            repo.delete_prices(engine, sid)
            job.rows += repo.upsert_prices(engine, sid, frame)
        repo.replace_membership(
            engine,
            universe,
            [{"security_id": ids[r.ticker], "start_date": r.start_date, "end_date": r.end_date}
             for r in m.membership.itertuples(index=False)],
        )
        job.rows += repo.upsert_factors(engine, universe, m.factors)
        job.details = {"config": cfg.to_dict(), "assets": len(ids), "days": len(m.prices)}
        return {"rows": job.rows, **job.details}
