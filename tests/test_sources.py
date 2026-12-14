# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Parsers and the price source, on small handmade fixtures (no network)."""

import hashlib
import json
from decimal import Decimal

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from inertia.data import french, wikipedia
from inertia.data.defeatbeta import DefeatBetaSource, IntegrityError, to_vendor_symbol

CONSTITUENTS_HTML = """
<table id="constituents"><tr><th>Symbol</th><th>Security</th><th>GICS Sector</th><th>GICS Sub-Industry</th>
<th>Headquarters Location</th><th>Date added</th><th>CIK</th><th>Founded</th></tr>
<tr><td>AAA</td><td>Alpha Inc.[1]</td><td>Energy</td><td>Oil</td><td>X</td><td>2010-03-01</td><td>1</td><td>1900</td></tr>
<tr><td>BRK.B</td><td>Berkshire</td><td>Financials</td><td>Insurance</td><td>Y</td><td>2008-02-01</td><td>2</td><td>1839</td></tr>
<tr><td>NEW</td><td>Renamed Co</td><td>Tech</td><td>Software</td><td>Z</td><td>2014-06-02</td><td>3</td><td>2001</td></tr>
<tr><td>OLDM</td><td>Old Member</td><td>Utilities</td><td>Power</td><td>Z</td><td></td><td>4</td><td>1950</td></tr>
</table>"""

CHANGES_HTML = """
<table id="changes">
<tr><th rowspan="2">Effective Date</th><th colspan="2">Added</th><th colspan="2">Removed</th><th rowspan="2">Reason</th><th rowspan="2">Refs</th></tr>
<tr><th>Ticker</th><th>Security</th><th>Ticker</th><th>Security</th></tr>
<tr><td>March 1, 2010</td><td>AAA</td><td>Alpha</td><td>GONE</td><td>Gone Corp</td><td>Acquired</td><td>[1]</td></tr>
<tr><td>June 2, 2014</td><td>OLDT</td><td>Renamed Co</td><td>LOSR</td><td>Loser Inc</td><td>Market cap</td><td>[2]</td></tr>
<tr><td>May 5, 2016</td><td>TEMP</td><td>Temp Co</td><td></td><td></td><td>Spin-off</td><td>[3]</td></tr>
<tr><td>May 5, 2019</td><td></td><td></td><td>TEMP</td><td>Temp Co</td><td>Acquired</td><td>[4]</td></tr>
</table>"""


def test_parse_constituents():
    df = wikipedia.parse_constituents(CONSTITUENTS_HTML)
    assert df["ticker"].tolist() == ["AAA", "BRK.B", "NEW", "OLDM"]
    assert df.loc[0, "name"] == "Alpha Inc."
    assert df.loc[0, "date_added"] == pd.Timestamp("2010-03-01")
    assert pd.isna(df.loc[3, "date_added"])


def test_parse_changes_handles_two_level_header():
    df = wikipedia.parse_changes(CHANGES_HTML)
    assert len(df) == 4
    assert df.loc[0, "removed_ticker"] == "GONE"
    assert pd.isna(df.loc[2, "removed_ticker"])


def test_build_membership_point_in_time():
    b = wikipedia.build_membership(wikipedia.parse_constituents(CONSTITUENTS_HTML), wikipedia.parse_changes(CHANGES_HTML))
    iv = b.intervals.set_index("ticker")
    assert pd.isna(iv.loc["GONE", "start_date"]) and iv.loc["GONE", "end_date"] == pd.Timestamp("2010-03-01")
    assert iv.loc["AAA", "start_date"] == pd.Timestamp("2010-03-01") and pd.isna(iv.loc["AAA", "end_date"])
    assert iv.loc["TEMP", "start_date"] == pd.Timestamp("2016-05-05") and iv.loc["TEMP", "end_date"] == pd.Timestamp("2019-05-05")
    assert pd.isna(iv.loc["OLDM", "start_date"]) and pd.isna(iv.loc["OLDM", "end_date"])
    assert "OLDT" in b.unresolved  # added under an old ticker, now listed as NEW: not double counted
    assert "OLDT" not in iv.index


def test_clean_ticker():
    assert wikipedia.clean_ticker(" alle|[3] ") == "ALLE"
    assert wikipedia.clean_ticker(float("nan")) is None
    assert to_vendor_symbol("BRK.B") == "BRK-B"


FRENCH_DAILY = """This file was created by CMPT_ME_BEME_RETS using the 202610 CRSP database.

,Mkt-RF,SMB,HML,RF
20260105,    1.00,   -0.50,    0.25,    0.02
20260106,   -99.99,    0.10,    0.00,    0.02

Copyright 2026 Eugene F. Fama and Kenneth R. French
"""

FRENCH_MONTHLY = """Monthly momentum
,WML
202601,   2.00
202602,  -1.00

 Annual Factors: January-December
,WML
2025,  10.00
"""


def test_parse_french_daily_and_monthly():
    d = french.parse_french_csv(FRENCH_DAILY)
    assert list(d.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert d.loc["2026-01-05", "Mkt-RF"] == pytest.approx(0.01)
    assert pd.isna(d.loc["2026-01-06", "Mkt-RF"])
    m = french.parse_french_csv(FRENCH_MONTHLY)
    assert list(m.columns) == ["Mom"]
    assert list(m.index) == [pd.Timestamp("2026-01-31"), pd.Timestamp("2026-02-28")]  # annual block ignored


# ---- price source -------------------------------------------------------------------------------------------
def _write_vendor_files(root):
    dec = pa.decimal128(16, 4)
    prices = pa.table(
        {
            "symbol": ["AAA"] * 4 + ["BRK-B"] * 2,
            "report_date": ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-02", "2024-01-03"],
            "open": pa.array([Decimal("50")] * 6, dec),
            "close": pa.array([Decimal(x) for x in ("50", "51", "26", "27", "400", "401")], dec),
            "high": pa.array([Decimal("52")] * 6, dec),
            "low": pa.array([Decimal("49")] * 6, dec),
            "volume": pa.array([1000] * 6, pa.int64()),
        }
    )
    pq.write_table(prices, root / "stock_prices.parquet")
    pq.write_table(pa.table({"symbol": ["AAA"], "report_date": ["2024-01-04"], "split_factor": ["2:1"]}), root / "stock_split_events.parquet")
    pq.write_table(pa.table({"symbol": ["AAA"], "report_date": ["2024-01-05"], "amount": pa.array([Decimal("0.5")], pa.decimal128(20, 4))}),
                   root / "stock_dividend_events.parquet")
    pq.write_table(pa.table({"symbol": ["AAA"], "sector": ["Energy"], "industry": ["Oil"], "country": ["US"]}), root / "stock_profile.parquet")


def test_histories_from_vendor_files(tmp_path):
    _write_vendor_files(tmp_path)
    src = DefeatBetaSource(session=None, root=tmp_path)
    h = src.histories(["AAA", "BRK.B", "MISSING"])
    assert set(h) == {"AAA", "BRK.B"}
    p = h["AAA"].prices
    # the split on 01-04 was not restated in this toy series (50, 51 -> 26), so it is detected and not doubled
    assert p["close"].tolist() == [50.0, 51.0, 26.0, 27.0]
    tr = p["adj_close"]
    assert tr.iloc[2] / tr.iloc[1] - 1 == pytest.approx(26 * 2 / 51 - 1)
    assert tr.iloc[3] / tr.iloc[2] - 1 == pytest.approx((27 + 0.5) / 26 - 1)
    assert src.profiles(["AAA"]).loc["AAA", "sector"] == "Energy"


class FakeSession:
    def __init__(self, files: dict[str, bytes], spec: dict):
        self.files, self.spec, self.downloads = files, spec, 0

    def get(self, url):
        spec = self.spec

        class R:
            def raise_for_status(self):
                pass

            def json(self):
                return spec

        return R()

    def download(self, url, dest):
        self.downloads += 1
        dest.write_bytes(self.files[url.rsplit("/", 1)[-1]])
        return len(self.files[url.rsplit("/", 1)[-1]])


def test_sync_verifies_hashes_and_skips_unchanged(tmp_path):
    payload = b"parquet bytes"
    sha = hashlib.sha256(payload).hexdigest()
    spec = {"files": {"US/stock_prices.parquet": "t1"}, "hashes": {"US/stock_prices.parquet": sha}}
    sess = FakeSession({"stock_prices.parquet": payload}, spec)
    src = DefeatBetaSource(sess, tmp_path)
    assert src.sync(keys=("prices",))["files"]["prices"] == "downloaded"
    assert src.sync(keys=("prices",))["files"]["prices"] == "unchanged"
    assert sess.downloads == 1
    assert json.loads((tmp_path / "manifest.json").read_text())["US/stock_prices.parquet"]["sha256"] == sha


def test_sync_rejects_corrupted_download(tmp_path):
    spec = {"files": {"US/stock_prices.parquet": "t1"}, "hashes": {"US/stock_prices.parquet": "0" * 64}}
    src = DefeatBetaSource(FakeSession({"stock_prices.parquet": b"tampered"}, spec), tmp_path)
    with pytest.raises(IntegrityError):
        src.sync(keys=("prices",))
    assert not (tmp_path / "stock_prices.parquet").exists()
