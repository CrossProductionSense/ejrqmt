# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Assemble a MarketData bundle for a universe from the database."""

from __future__ import annotations

import threading
from collections import OrderedDict

import pandas as pd
from sqlalchemy import Engine

from inertia.data.cleaning import clean_prices
from inertia.db import repository as repo
from inertia.research.engine import MarketData
from inertia.research.spec import BacktestConfig

DEFAULT_FACTORS = {"sp500": "us", "synthetic": "synthetic"}


def _clean_calendar(prices: pd.DataFrame, min_share: float = 0.5) -> pd.DataFrame:
    """Drop dates on which only a handful of securities printed (stray vendor rows on holidays)."""
    counts = prices.notna().sum(axis=1)
    typical = counts.rolling(21, min_periods=1, center=True).median()
    return prices[counts >= min_share * typical]


def load_market_data(
    engine: Engine, universe: str, benchmark: str | None = None, factor_dataset: str | None = None
) -> MarketData:
    panels = repo.load_prices(engine, universe=universe, fields=("adj_close", "close"))
    prices = _clean_calendar(panels["adj_close"])
    if prices.empty:
        raise LookupError(f"no prices stored for universe {universe!r}; run ingestion first")
    prices, cleaning = clean_prices(prices)
    close = panels["close"].reindex(prices.index).where(prices.notna())
    membership = repo.membership_mask(repo.load_membership(engine, universe), prices.index, prices.columns)

    factor_dataset = factor_dataset or DEFAULT_FACTORS.get(universe, "us")
    factors = repo.load_factors(engine, factor_dataset)
    if factors.empty and factor_dataset != "us":
        factors = repo.load_factors(engine, "us")
    rf = factors["RF"].reindex(prices.index).ffill() if "RF" in factors else None

    bench = None
    if benchmark:
        bp = repo.load_prices(engine, tickers=[benchmark], fields=("adj_close",))["adj_close"]
        if not bp.empty:
            bench = bp[benchmark].pct_change(fill_method=None).reindex(prices.index)
    data = MarketData(prices=prices, close=close, membership=membership, rf=rf, benchmark=bench, factors=factors)
    data.cleaning = {"bad_print_days": sum(cleaning.values()), "tickers": cleaning}
    return data


class MarketDataCache:
    """Small LRU so the API doesn't reload a 4M-row panel for every request. Keyed on the data fingerprint, so
    new ingestion automatically invalidates it."""

    def __init__(self, engine: Engine, max_items: int = 4):
        self.engine = engine
        self.max_items = max_items
        self._items: OrderedDict[tuple, MarketData] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, cfg: BacktestConfig) -> MarketData:
        key = (cfg.universe, cfg.benchmark, cfg.factor_dataset, repo.data_version(self.engine))
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
        data = load_market_data(self.engine, cfg.universe, cfg.benchmark, cfg.factor_dataset)
        with self._lock:
            self._items[key] = data
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)
        return data
