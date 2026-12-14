# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Relational schema.

Prices are stored "as traded" (unadjusted close, volume) together with the corporate actions that explain the
jumps, plus `adj_close`, a total-return index built forward from those raw inputs. Keeping the raw series means
price-level filters (e.g. "close >= $5") can be evaluated without the look-ahead that vendor back-adjustment
introduces, and appending new days never requires restating history.
"""

from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import (
    JSON,
    BigInteger,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Security(Base):
    __tablename__ = "securities"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    name: Mapped[str | None] = mapped_column(String(200))
    asset_type: Mapped[str] = mapped_column(String(16), default="equity")  # equity | etf | synthetic
    sector: Mapped[str | None] = mapped_column(String(64))
    industry: Mapped[str | None] = mapped_column(String(128))
    country: Mapped[str | None] = mapped_column(String(64))
    region: Mapped[str | None] = mapped_column(String(16))  # US | DM | EM
    currency: Mapped[str | None] = mapped_column(String(8))
    exchange: Mapped[str | None] = mapped_column(String(32))
    source: Mapped[str] = mapped_column(String(32), default="yahoo")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    prices: Mapped[list[DailyPrice]] = relationship(back_populates="security", cascade="all, delete-orphan")


class DailyPrice(Base):
    __tablename__ = "daily_prices"

    security_id: Mapped[int] = mapped_column(ForeignKey("securities.id", ondelete="CASCADE"), primary_key=True)
    date: Mapped[date] = mapped_column(Date, primary_key=True)
    open: Mapped[float | None] = mapped_column(Float)
    high: Mapped[float | None] = mapped_column(Float)
    low: Mapped[float | None] = mapped_column(Float)
    close: Mapped[float] = mapped_column(Float)  # as traded on that day
    adj_close: Mapped[float] = mapped_column(Float)  # total-return index (splits + dividends reinvested)
    volume: Mapped[float | None] = mapped_column(Float)  # shares, as traded

    security: Mapped[Security] = relationship(back_populates="prices")

    __table_args__ = (Index("ix_daily_prices_date", "date"),)


class CorporateAction(Base):
    __tablename__ = "corporate_actions"

    security_id: Mapped[int] = mapped_column(ForeignKey("securities.id", ondelete="CASCADE"), primary_key=True)
    date: Mapped[date] = mapped_column(Date, primary_key=True)
    action_type: Mapped[str] = mapped_column(String(16), primary_key=True)  # dividend | split
    value: Mapped[float] = mapped_column(Float)  # cash per share as traded, or split ratio (new/old shares)


class UniverseMembership(Base):
    """Point-in-time membership: a security belongs to `universe` on dates in [start_date, end_date)."""

    __tablename__ = "universe_membership"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    universe: Mapped[str] = mapped_column(String(32), index=True)
    security_id: Mapped[int] = mapped_column(ForeignKey("securities.id", ondelete="CASCADE"))
    start_date: Mapped[date | None] = mapped_column(Date)  # None: member before the source's coverage begins
    end_date: Mapped[date | None] = mapped_column(Date)  # None: still a member

    __table_args__ = (UniqueConstraint("universe", "security_id", "start_date", name="uq_membership_interval"),)


class FactorReturn(Base):
    __tablename__ = "factor_returns"

    dataset: Mapped[str] = mapped_column(String(32), primary_key=True)  # us | developed | synthetic
    factor: Mapped[str] = mapped_column(String(16), primary_key=True)  # Mkt-RF, SMB, HML, Mom, RF
    date: Mapped[date] = mapped_column(Date, primary_key=True)
    value: Mapped[float] = mapped_column(Float)  # decimal daily return


class IngestionRun(Base):
    __tablename__ = "ingestion_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16), default="running")  # running | success | partial | failed
    started_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime)
    rows_written: Mapped[int] = mapped_column(BigInteger, default=0)
    details: Mapped[dict | None] = mapped_column(JSON)


class BacktestRun(Base):
    __tablename__ = "backtest_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128))
    config: Mapped[dict] = mapped_column(JSON)
    config_hash: Mapped[str] = mapped_column(String(64), index=True)
    data_version: Mapped[str] = mapped_column(String(64))
    code_version: Mapped[str] = mapped_column(String(32))
    metrics: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    notes: Mapped[str | None] = mapped_column(Text)


class BacktestDaily(Base):
    __tablename__ = "backtest_daily"

    run_id: Mapped[int] = mapped_column(ForeignKey("backtest_runs.id", ondelete="CASCADE"), primary_key=True)
    date: Mapped[date] = mapped_column(Date, primary_key=True)
    gross_return: Mapped[float] = mapped_column(Float)
    net_return: Mapped[float] = mapped_column(Float)
    cost: Mapped[float] = mapped_column(Float)
    turnover: Mapped[float] = mapped_column(Float)
    rf: Mapped[float] = mapped_column(Float)
    benchmark_return: Mapped[float | None] = mapped_column(Float)


class BacktestWeight(Base):
    __tablename__ = "backtest_weights"

    run_id: Mapped[int] = mapped_column(ForeignKey("backtest_runs.id", ondelete="CASCADE"), primary_key=True)
    date: Mapped[date] = mapped_column(Date, primary_key=True)  # trade date
    security_id: Mapped[int] = mapped_column(ForeignKey("securities.id", ondelete="CASCADE"), primary_key=True)
    weight: Mapped[float] = mapped_column(Float)
