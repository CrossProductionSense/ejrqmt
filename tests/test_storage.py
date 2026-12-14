"""Repository and ingestion bookkeeping against a temporary SQLite database."""

import numpy as np
import pandas as pd
import pytest

from inertia.data.adjustments import PriceHistory, build_history
from inertia.data.pipeline import generate_synthetic, interval_checks, store_history
from inertia.data.synthetic import SyntheticConfig
from inertia.db import repository as repo
from inertia.research.loader import load_market_data


def _hist(ticker, closes, start="2024-01-01"):
    idx = pd.bdate_range(start, periods=len(closes))
    bars = pd.DataFrame({"open": closes, "high": closes, "low": closes, "close": closes, "volume": 1e6}, index=idx)
    return build_history(ticker, bars)


def test_upsert_is_idempotent(engine):
    ids = repo.upsert_securities(engine, [{"ticker": "AAA", "name": "A"}, {"ticker": "BBB", "sector": "Tech"}])
    h = _hist("AAA", [10.0, 11.0, 12.0])
    repo.upsert_prices(engine, ids["AAA"], h.prices)
    repo.upsert_prices(engine, ids["AAA"], h.prices)
    assert repo.table_counts(engine)["daily_prices"] == 3
    assert repo.upsert_securities(engine, [{"ticker": "AAA", "name": "A2"}]) == {"AAA": ids["AAA"]}
    assert repo.get_security(engine, "AAA")["name"] == "A2"


def test_membership_intervals_are_end_exclusive(engine):
    ids = repo.upsert_securities(engine, [{"ticker": "AAA"}, {"ticker": "BBB"}])
    repo.replace_membership(engine, "u", [
        {"security_id": ids["AAA"], "start_date": "2024-01-03", "end_date": "2024-01-05"},
        {"security_id": ids["BBB"], "start_date": None, "end_date": None},
    ])
    assert repo.members_as_of(engine, "u", "2024-01-04") == ["AAA", "BBB"]
    assert repo.members_as_of(engine, "u", "2024-01-05") == ["BBB"]
    idx = pd.bdate_range("2024-01-01", periods=6)
    mask = repo.membership_mask(repo.load_membership(engine, "u"), idx, ["AAA", "BBB"])
    assert mask["AAA"].tolist() == [False, False, True, True, False, False]
    assert mask["BBB"].all()


def test_store_history_full_append_restate(engine):
    sid = repo.upsert_securities(engine, [{"ticker": "AAA"}])["AAA"]
    closes = list(100 + np.arange(30, dtype=float))
    assert store_history(engine, sid, _hist("AAA", closes[:20]))["status"] == "full"
    out = store_history(engine, sid, _hist("AAA", closes))
    assert out == {"ticker": "AAA", "status": "appended", "rows": 10}
    stored = repo.price_history(engine, "AAA")
    full = _hist("AAA", closes).prices
    np.testing.assert_allclose(stored["adj_close"].to_numpy(), full["adj_close"].to_numpy())
    assert store_history(engine, sid, _hist("AAA", closes))["status"] == "unchanged"
    revised = [c * 1.01 for c in closes]  # vendor restated history
    assert store_history(engine, sid, _hist("AAA", revised))["status"] == "restated"
    assert repo.price_history(engine, "AAA")["close"].iloc[0] == pytest.approx(101.0)


def test_interval_checks_flag_collisions():
    idx = pd.bdate_range("2024-01-01", periods=10)
    close = pd.DataFrame({"BIG": 50.0, "TINY": 0.05}, index=idx)
    vol = pd.DataFrame({"BIG": 1e6, "TINY": 1e3}, index=idx)
    iv = pd.DataFrame({"ticker": ["BIG", "TINY", "NONE"], "start_date": [pd.NaT] * 3, "end_date": [pd.NaT] * 3})
    out = interval_checks(close, vol, iv, idx, idx[0].date())
    assert out["coverage"].tolist() == [1.0, 1.0, 0.0]
    assert out.loc[0, "median_dollar_volume"] == pytest.approx(5e7)
    assert out.loc[1, "median_dollar_volume"] < 1e6


def test_synthetic_roundtrip_through_database(engine):
    generate_synthetic(engine, SyntheticConfig(n_assets=30, start="2015-01-01", end="2017-12-31"))
    data = load_market_data(engine, "synthetic")
    assert data.prices.shape[1] == 30
    assert data.membership.any().all()
    assert data.rf is not None and data.rf.notna().all()
    assert [u["universe"] for u in repo.list_universes(engine)] == ["synthetic"]
    assert repo.recent_ingestions(engine, 1)[0]["status"] == "success"


def test_failed_job_is_recorded(engine, monkeypatch):
    from inertia.data import pipeline

    def boom(cfg):
        raise RuntimeError("generator exploded")

    monkeypatch.setattr(pipeline, "generate_market", boom)
    with pytest.raises(RuntimeError):
        generate_synthetic(engine)
    run = repo.recent_ingestions(engine, 1)[0]
    assert run["status"] == "failed" and "exploded" in run["details"]["error"]


def test_empty_history_is_empty():
    assert PriceHistory("X", pd.DataFrame()).empty
