# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from inertia.data.synthetic import SyntheticConfig, generate_market
from inertia.db.repository import membership_mask
from inertia.db.session import init_db, make_engine
from inertia.research.engine import MarketData


@pytest.fixture
def engine(tmp_path):
    eng = make_engine(f"sqlite:///{tmp_path / 'test.db'}")
    init_db(eng)
    return eng


def small_market(dispersion: float = 0.15, seed: int = 3, n_assets: int = 120, persistence: float = 0.97):
    cfg = SyntheticConfig(
        n_assets=n_assets, start="2010-01-01", end="2019-12-31", seed=seed, alpha_dispersion=dispersion,
        alpha_persistence=persistence,
    )
    return generate_market(cfg)


def to_market_data(m) -> MarketData:
    mask = membership_mask(m.membership, m.prices.index, m.prices.columns)
    return MarketData(prices=m.prices, close=m.prices, membership=mask, rf=m.factors["RF"], factors=m.factors)


@pytest.fixture(scope="session")
def synthetic():
    return small_market()


@pytest.fixture
def market_data(synthetic):
    return to_market_data(synthetic)


def make_prices(returns: dict[str, list[float]], start: str = "2020-01-01", base: float = 100.0) -> pd.DataFrame:
    """Price panel from per-asset daily return lists (NaN allowed)."""
    n = len(next(iter(returns.values())))
    idx = pd.bdate_range(start, periods=n + 1)
    cols = {}
    for t, rs in returns.items():
        p = [base]
        for r in rs:
            p.append(np.nan if r is None or (isinstance(r, float) and np.isnan(r)) else (p[-1] if np.isnan(p[-1]) else p[-1]) * (1 + r))
        cols[t] = p
    return pd.DataFrame(cols, index=idx, dtype=float)
