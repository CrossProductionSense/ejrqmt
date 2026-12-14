# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Data access layer: bulk upserts on the write side, wide pandas panels on the read side."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine, Table, bindparam, case, delete, func, select, text, update
from sqlalchemy.dialects import postgresql, sqlite

from inertia.db.models import (
    BacktestDaily,
    BacktestRun,
    BacktestWeight,
    CorporateAction,
    DailyPrice,
    FactorReturn,
    IngestionRun,
    Security,
    UniverseMembership,
)

CHUNK = 5000


# ----------------------------------------------------------------------------------------------------------------
# generic helpers
# ----------------------------------------------------------------------------------------------------------------
def _dialect_insert(engine: Engine, table: Table):
    name = engine.dialect.name
    if name == "sqlite":
        return sqlite.insert(table)
    if name == "postgresql":
        return postgresql.insert(table)
    raise NotImplementedError(f"upsert not implemented for dialect {name!r}")


def upsert(
    engine: Engine,
    table: Table,
    rows: Sequence[dict[str, Any]],
    key_cols: Sequence[str],
    update_cols: Sequence[str] | None = None,
) -> int:
    """INSERT ... ON CONFLICT (key) DO UPDATE, executed in chunks with executemany."""
    if not rows:
        return 0
    if update_cols is None:
        update_cols = [c for c in rows[0] if c not in key_cols]
    stmt = _dialect_insert(engine, table)
    if update_cols:
        stmt = stmt.on_conflict_do_update(
            index_elements=list(key_cols), set_={c: stmt.excluded[c] for c in update_cols}
        )
    else:
        stmt = stmt.on_conflict_do_nothing(index_elements=list(key_cols))
    with engine.begin() as conn:
        for i in range(0, len(rows), CHUNK):
            conn.execute(stmt, list(rows[i : i + CHUNK]))
    return len(rows)


def _clean(value: Any) -> Any:
    """numpy/pandas scalars -> plain Python (NaN -> None) so every DB driver accepts them."""
    if value is None:
        return None
    if isinstance(value, float | np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, pd.Timestamp):
        return value.date()
    return value


def _to_date(value: Any) -> date | None:
    if value is None or (not isinstance(value, str) and pd.isna(value)):  # None, NaN and NaT
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return pd.Timestamp(value).date()


# ----------------------------------------------------------------------------------------------------------------
# securities
# ----------------------------------------------------------------------------------------------------------------
def upsert_securities(engine: Engine, records: Iterable[dict[str, Any]]) -> dict[str, int]:
    rows = [{k: _clean(v) for k, v in r.items()} for r in records]
    if not rows:
        return {}
    keys = sorted({k for r in rows for k in r})  # executemany needs identical keys in every row
    rows = [{k: r.get(k) for k in keys} for r in rows]
    upsert(engine, Security.__table__, rows, ["ticker"])
    return security_ids(engine, [r["ticker"] for r in rows])


def security_ids(engine: Engine, tickers: Iterable[str] | None = None) -> dict[str, int]:
    q = select(Security.ticker, Security.id)
    if tickers is not None:
        q = q.where(Security.ticker.in_(list(tickers)))
    with engine.connect() as conn:
        return {t: i for t, i in conn.execute(q)}


def list_securities(engine: Engine, universe: str | None = None, limit: int = 100, offset: int = 0) -> list[dict]:
    q = select(Security).order_by(Security.ticker).limit(limit).offset(offset)
    if universe:
        members = select(UniverseMembership.security_id).where(UniverseMembership.universe == universe)
        q = q.where(Security.id.in_(members))
    with engine.connect() as conn:
        return [dict(r._mapping) for r in conn.execute(q.with_only_columns(*Security.__table__.columns))]


def get_security(engine: Engine, ticker: str) -> dict | None:
    with engine.connect() as conn:
        row = conn.execute(select(*Security.__table__.columns).where(Security.ticker == ticker)).first()
    return dict(row._mapping) if row else None


# ----------------------------------------------------------------------------------------------------------------
# prices and corporate actions
# ----------------------------------------------------------------------------------------------------------------
PRICE_FIELDS = ("open", "high", "low", "close", "adj_close", "volume")


def upsert_prices(engine: Engine, security_id: int, frame: pd.DataFrame) -> int:
    """`frame` is indexed by date and has (a subset of) PRICE_FIELDS; close and adj_close are required."""
    if frame.empty:
        return 0
    cols = [c for c in PRICE_FIELDS if c in frame.columns]
    rows = []
    for d, rec in zip(frame.index, frame[cols].itertuples(index=False, name=None)):
        row = {"security_id": security_id, "date": _to_date(d)}
        row.update({c: _clean(v) for c, v in zip(cols, rec)})
        rows.append(row)
    return upsert(engine, DailyPrice.__table__, rows, ["security_id", "date"])


def upsert_actions(engine: Engine, security_id: int, actions: pd.DataFrame) -> int:
    """`actions` has columns date, action_type, value."""
    if actions is None or actions.empty:
        return 0
    rows = [
        {"security_id": security_id, "date": _to_date(r.date), "action_type": r.action_type, "value": float(r.value)}
        for r in actions.itertuples(index=False)
    ]
    return upsert(engine, CorporateAction.__table__, rows, ["security_id", "date", "action_type"])


def delete_prices(engine: Engine, security_id: int) -> None:
    with engine.begin() as conn:
        conn.execute(delete(DailyPrice).where(DailyPrice.security_id == security_id))
        conn.execute(delete(CorporateAction).where(CorporateAction.security_id == security_id))


def price_tail(engine: Engine, security_id: int, n: int = 10) -> pd.DataFrame:
    q = (
        select(DailyPrice.date, DailyPrice.close, DailyPrice.adj_close)
        .where(DailyPrice.security_id == security_id)
        .order_by(DailyPrice.date.desc())
        .limit(n)
    )
    with engine.connect() as conn:
        df = pd.DataFrame(conn.execute(q).all(), columns=["date", "close", "adj_close"])
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").set_index("date")


def last_price_dates(engine: Engine) -> dict[int, date]:
    q = select(DailyPrice.security_id, func.max(DailyPrice.date)).group_by(DailyPrice.security_id)
    with engine.connect() as conn:
        return {sid: _to_date(d) for sid, d in conn.execute(q)}


def load_prices(
    engine: Engine,
    tickers: Sequence[str] | None = None,
    universe: str | None = None,
    start: date | str | None = None,
    end: date | str | None = None,
    fields: Sequence[str] = ("adj_close", "close"),
) -> dict[str, pd.DataFrame]:
    """Return {field: DataFrame(date x ticker)}. Selecting by universe includes every security that was ever a
    member, so point-in-time filtering is applied later with `membership_mask`, never by the SQL query."""
    bad = set(fields) - set(PRICE_FIELDS)
    if bad:
        raise ValueError(f"unknown price fields {bad}")
    cols = ", ".join(f"p.{f}" for f in fields)
    sql = f"SELECT s.ticker, p.date, {cols} FROM daily_prices p JOIN securities s ON s.id = p.security_id WHERE 1=1"
    params: dict[str, Any] = {}
    if universe:
        sql += " AND p.security_id IN (SELECT security_id FROM universe_membership WHERE universe = :universe)"
        params["universe"] = universe
    if start is not None:
        sql += " AND p.date >= :start"
        params["start"] = _to_date(start)
    if end is not None:
        sql += " AND p.date <= :end"
        params["end"] = _to_date(end)
    stmt = text(sql)
    if tickers is not None:
        sql += " AND s.ticker IN :tickers"
        stmt = text(sql).bindparams(bindparam("tickers", expanding=True))
        params["tickers"] = list(tickers)
    with engine.connect() as conn:
        long = pd.read_sql(stmt, conn, params=params)
    out = {}
    if long.empty:
        return {f: pd.DataFrame() for f in fields}
    long["date"] = pd.to_datetime(long["date"])
    for f in fields:
        wide = long.pivot(index="date", columns="ticker", values=f).sort_index()
        wide.columns.name = None
        out[f] = wide.astype(float)
    return out


def price_history(engine: Engine, ticker: str, start=None, end=None) -> pd.DataFrame:
    sec = get_security(engine, ticker)
    if sec is None:
        return pd.DataFrame()
    q = select(*[getattr(DailyPrice, f) for f in ("date", *PRICE_FIELDS)]).where(DailyPrice.security_id == sec["id"])
    if start is not None:
        q = q.where(DailyPrice.date >= _to_date(start))
    if end is not None:
        q = q.where(DailyPrice.date <= _to_date(end))
    with engine.connect() as conn:
        df = pd.DataFrame(conn.execute(q.order_by(DailyPrice.date)).all(), columns=["date", *PRICE_FIELDS])
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df


def load_actions(engine: Engine, ticker: str) -> pd.DataFrame:
    sec = get_security(engine, ticker)
    if sec is None:
        return pd.DataFrame(columns=["date", "action_type", "value"])
    q = (
        select(CorporateAction.date, CorporateAction.action_type, CorporateAction.value)
        .where(CorporateAction.security_id == sec["id"])
        .order_by(CorporateAction.date)
    )
    with engine.connect() as conn:
        return pd.DataFrame(conn.execute(q).all(), columns=["date", "action_type", "value"])


# ----------------------------------------------------------------------------------------------------------------
# universes
# ----------------------------------------------------------------------------------------------------------------
def replace_membership(engine: Engine, universe: str, rows: Sequence[dict[str, Any]]) -> int:
    clean = [
        {
            "universe": universe,
            "security_id": int(r["security_id"]),
            "start_date": _to_date(r.get("start_date")),
            "end_date": _to_date(r.get("end_date")),
        }
        for r in rows
    ]
    with engine.begin() as conn:
        conn.execute(delete(UniverseMembership).where(UniverseMembership.universe == universe))
        if clean:
            conn.execute(UniverseMembership.__table__.insert(), clean)
    return len(clean)


def load_membership(engine: Engine, universe: str) -> pd.DataFrame:
    q = (
        select(Security.ticker, UniverseMembership.start_date, UniverseMembership.end_date)
        .join(Security, Security.id == UniverseMembership.security_id)
        .where(UniverseMembership.universe == universe)
    )
    with engine.connect() as conn:
        df = pd.DataFrame(conn.execute(q).all(), columns=["ticker", "start_date", "end_date"])
    for c in ("start_date", "end_date"):
        df[c] = pd.to_datetime(df[c])
    return df


def membership_mask(membership: pd.DataFrame, index: pd.DatetimeIndex, columns: Sequence[str]) -> pd.DataFrame:
    """Boolean (date x ticker) frame: True where the ticker was a member on that date (start <= d < end)."""
    mask = np.zeros((len(index), len(columns)), dtype=bool)
    pos = {t: i for i, t in enumerate(columns)}
    values = index.values
    for row in membership.itertuples(index=False):
        j = pos.get(row.ticker)
        if j is None:
            continue
        lo = 0 if pd.isna(row.start_date) else np.searchsorted(values, np.datetime64(row.start_date), side="left")
        hi = len(index) if pd.isna(row.end_date) else np.searchsorted(values, np.datetime64(row.end_date), side="left")
        mask[lo:hi, j] = True
    return pd.DataFrame(mask, index=index, columns=list(columns))


def members_as_of(engine: Engine, universe: str, as_of: date | str) -> list[str]:
    d = _to_date(as_of)
    q = (
        select(Security.ticker)
        .join(UniverseMembership, Security.id == UniverseMembership.security_id)
        .where(UniverseMembership.universe == universe)
        .where((UniverseMembership.start_date.is_(None)) | (UniverseMembership.start_date <= d))
        .where((UniverseMembership.end_date.is_(None)) | (UniverseMembership.end_date > d))
        .order_by(Security.ticker)
    )
    with engine.connect() as conn:
        return [r[0] for r in conn.execute(q)]


def list_universes(engine: Engine) -> list[dict]:
    q = (
        select(
            UniverseMembership.universe,
            func.count(func.distinct(UniverseMembership.security_id)),
            func.sum(case((UniverseMembership.end_date.is_(None), 1), else_=0)),
        )
        .group_by(UniverseMembership.universe)
        .order_by(UniverseMembership.universe)
    )
    with engine.connect() as conn:
        return [
            {"universe": u, "securities_ever": int(n), "current_members": int(c or 0)} for u, n, c in conn.execute(q)
        ]


# ----------------------------------------------------------------------------------------------------------------
# factors
# ----------------------------------------------------------------------------------------------------------------
def upsert_factors(engine: Engine, dataset: str, frame: pd.DataFrame) -> int:
    rows = []
    for factor in frame.columns:
        s = frame[factor].dropna()
        rows.extend(
            {"dataset": dataset, "factor": str(factor), "date": _to_date(d), "value": float(v)}
            for d, v in s.items()
        )
    return upsert(engine, FactorReturn.__table__, rows, ["dataset", "factor", "date"])


def load_factors(engine: Engine, dataset: str, start=None, end=None) -> pd.DataFrame:
    q = select(FactorReturn.date, FactorReturn.factor, FactorReturn.value).where(FactorReturn.dataset == dataset)
    if start is not None:
        q = q.where(FactorReturn.date >= _to_date(start))
    if end is not None:
        q = q.where(FactorReturn.date <= _to_date(end))
    with engine.connect() as conn:
        long = pd.DataFrame(conn.execute(q).all(), columns=["date", "factor", "value"])
    if long.empty:
        return pd.DataFrame()
    long["date"] = pd.to_datetime(long["date"])
    wide = long.pivot(index="date", columns="factor", values="value").sort_index()
    wide.columns.name = None
    return wide


# ----------------------------------------------------------------------------------------------------------------
# bookkeeping
# ----------------------------------------------------------------------------------------------------------------
def data_version(engine: Engine) -> str:
    """Cheap fingerprint of the stored data; saved with every backtest so results can be tied to a data state."""
    with engine.connect() as conn:
        n_prices, max_date = conn.execute(select(func.count(), func.max(DailyPrice.date))).one()
        n_members = conn.execute(select(func.count()).select_from(UniverseMembership)).scalar_one()
        n_factors = conn.execute(select(func.count()).select_from(FactorReturn)).scalar_one()
    raw = f"{n_prices}|{max_date}|{n_members}|{n_factors}"
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def table_counts(engine: Engine) -> dict[str, int]:
    out = {}
    with engine.connect() as conn:
        for model in (Security, DailyPrice, CorporateAction, UniverseMembership, FactorReturn, BacktestRun):
            out[model.__tablename__] = conn.execute(select(func.count()).select_from(model)).scalar_one()
        out["latest_price_date"] = str(conn.execute(select(func.max(DailyPrice.date))).scalar_one())
    return out


def start_ingestion(engine: Engine, job: str) -> int:
    with engine.begin() as conn:
        res = conn.execute(IngestionRun.__table__.insert().values(job=job, status="running"))
        return int(res.inserted_primary_key[0])


def finish_ingestion(engine: Engine, run_id: int, status: str, rows: int, details: dict | None = None) -> None:
    with engine.begin() as conn:
        conn.execute(
            update(IngestionRun)
            .where(IngestionRun.id == run_id)
            .values(status=status, rows_written=rows, details=details, finished_at=datetime.now())
        )


def recent_ingestions(engine: Engine, limit: int = 20) -> list[dict]:
    q = select(*IngestionRun.__table__.columns).order_by(IngestionRun.id.desc()).limit(limit)
    with engine.connect() as conn:
        return [dict(r._mapping) for r in conn.execute(q)]


# ----------------------------------------------------------------------------------------------------------------
# backtest persistence
# ----------------------------------------------------------------------------------------------------------------
def save_backtest(
    engine: Engine,
    *,
    name: str,
    config: dict,
    config_hash: str,
    data_version_: str,
    code_version: str,
    metrics: dict,
    daily: pd.DataFrame,
    weights: dict[pd.Timestamp, pd.Series],
) -> int:
    with engine.begin() as conn:
        res = conn.execute(
            BacktestRun.__table__.insert().values(
                name=name,
                config=config,
                config_hash=config_hash,
                data_version=data_version_,
                code_version=code_version,
                metrics=metrics,
            )
        )
        run_id = int(res.inserted_primary_key[0])
    daily_rows = [
        {
            "run_id": run_id,
            "date": _to_date(d),
            "gross_return": _clean(r.gross),
            "net_return": _clean(r.net),
            "cost": _clean(r.cost),
            "turnover": _clean(r.turnover),
            "rf": _clean(r.rf),
            "benchmark_return": _clean(r.benchmark),
        }
        for d, r in daily.iterrows()
    ]
    upsert(engine, BacktestDaily.__table__, daily_rows, ["run_id", "date"])
    ids = security_ids(engine)
    weight_rows = [
        {"run_id": run_id, "date": _to_date(d), "security_id": ids[t], "weight": float(w)}
        for d, s in weights.items()
        for t, w in s.items()
        if t in ids and w != 0
    ]
    upsert(engine, BacktestWeight.__table__, weight_rows, ["run_id", "date", "security_id"])
    return run_id


def list_backtests(engine: Engine, limit: int = 50) -> list[dict]:
    cols = [BacktestRun.id, BacktestRun.name, BacktestRun.created_at, BacktestRun.data_version, BacktestRun.metrics]
    q = select(*cols).order_by(BacktestRun.id.desc()).limit(limit)
    with engine.connect() as conn:
        return [dict(r._mapping) for r in conn.execute(q)]


def get_backtest(engine: Engine, run_id: int) -> dict | None:
    with engine.connect() as conn:
        row = conn.execute(select(*BacktestRun.__table__.columns).where(BacktestRun.id == run_id)).first()
    return dict(row._mapping) if row else None


def backtest_daily(engine: Engine, run_id: int) -> pd.DataFrame:
    cols = ["date", "gross_return", "net_return", "cost", "turnover", "rf", "benchmark_return"]
    q = select(*[getattr(BacktestDaily, c) for c in cols]).where(BacktestDaily.run_id == run_id)
    with engine.connect() as conn:
        df = pd.DataFrame(conn.execute(q.order_by(BacktestDaily.date)).all(), columns=cols)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df


def backtest_weights(engine: Engine, run_id: int, as_of: date | str | None = None) -> tuple[date | None, dict]:
    """Weights of the last rebalance on or before `as_of` (or the latest one)."""
    dq = select(func.max(BacktestWeight.date)).where(BacktestWeight.run_id == run_id)
    if as_of is not None:
        dq = dq.where(BacktestWeight.date <= _to_date(as_of))
    with engine.connect() as conn:
        d = conn.execute(dq).scalar_one()
        if d is None:
            return None, {}
        q = (
            select(Security.ticker, BacktestWeight.weight)
            .join(Security, Security.id == BacktestWeight.security_id)
            .where(BacktestWeight.run_id == run_id, BacktestWeight.date == d)
            .order_by(BacktestWeight.weight.desc())
        )
        return _to_date(d), {t: float(w) for t, w in conn.execute(q)}
