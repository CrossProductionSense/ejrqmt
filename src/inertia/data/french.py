# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Factor returns from the Kenneth R. French Data Library.

Used for the risk-free rate in Sharpe/Sortino, for factor attribution, and for the cross-region study of the
momentum premium (US, Europe, Japan, Asia Pacific ex Japan, Developed ex US, Emerging Markets).
"""

from __future__ import annotations

import io
import re
import zipfile

import numpy as np
import pandas as pd

from inertia.data.http import PoliteSession, RawCache, cached_get

BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"

# daily: risk-free rate + attribution for backtests
DAILY: dict[str, list[str]] = {
    "us": ["F-F_Research_Data_Factors_daily_CSV.zip", "F-F_Momentum_Factor_daily_CSV.zip"],
    "developed": ["Developed_3_Factors_Daily_CSV.zip", "Developed_Mom_Factor_Daily_CSV.zip"],
}
# monthly: the regional momentum study (Emerging Markets is only published monthly)
MONTHLY: dict[str, list[str]] = {
    "us_monthly": ["F-F_Research_Data_Factors_CSV.zip", "F-F_Momentum_Factor_CSV.zip"],
    "north_america_monthly": ["North_America_3_Factors_CSV.zip", "North_America_Mom_Factor_CSV.zip"],
    "europe_monthly": ["Europe_3_Factors_CSV.zip", "Europe_Mom_Factor_CSV.zip"],
    "japan_monthly": ["Japan_3_Factors_CSV.zip", "Japan_Mom_Factor_CSV.zip"],
    "asia_pacific_ex_japan_monthly": ["Asia_Pacific_ex_Japan_3_Factors_CSV.zip", "Asia_Pacific_ex_Japan_MOM_Factor_CSV.zip"],
    "developed_ex_us_monthly": ["Developed_ex_US_3_Factors_CSV.zip", "Developed_ex_US_Mom_Factor_CSV.zip"],
    "emerging_monthly": ["Emerging_5_Factors_CSV.zip", "Emerging_MOM_Factor_CSV.zip"],
}
DATASETS = {**DAILY, **MONTHLY}

_RENAME = {"WML": "Mom", "UMD": "Mom", "MOM": "Mom"}
_DATE_ROW = re.compile(r"^\s*(\d{8}|\d{6})\s*,")


def _parse_date(token: str) -> pd.Timestamp:
    token = token.strip()
    if len(token) == 8:
        return pd.Timestamp(f"{token[:4]}-{token[4:6]}-{token[6:]}")
    return pd.Timestamp(f"{token[:4]}-{token[4:]}-01") + pd.offsets.MonthEnd(0)


def parse_french_csv(text: str) -> pd.DataFrame:
    """Parse the first data block of a French library CSV: free-text preamble, a header line that starts with a
    comma, then YYYYMMDD (daily) or YYYYMM (monthly, stamped at month end) rows in percent. The annual block
    that follows monthly data is ignored. -99.99 marks missing values."""
    lines = text.splitlines()
    header_i = None
    for i, line in enumerate(lines):
        if line.strip().startswith(",") and i + 1 < len(lines) and _DATE_ROW.match(lines[i + 1]):
            header_i = i
            break
    if header_i is None:
        raise ValueError("no data block found")
    names = [_RENAME.get(c.strip(), c.strip()) for c in lines[header_i].split(",")[1:]]
    first_len = len(_DATE_ROW.match(lines[header_i + 1]).group(1))
    dates, values = [], []
    for line in lines[header_i + 1 :]:
        m = _DATE_ROW.match(line)
        if not m or len(m.group(1)) != first_len:
            break
        parts = [p.strip() for p in line.split(",")]
        dates.append(_parse_date(parts[0]))
        values.append([float(p) for p in parts[1 : 1 + len(names)]])
    df = pd.DataFrame(values, index=pd.DatetimeIndex(dates, name="date"), columns=names)
    return df.replace(-99.99, np.nan) / 100.0


def fetch_dataset(name: str, session: PoliteSession, cache: RawCache | None = None) -> pd.DataFrame:
    if name not in DATASETS:
        raise KeyError(f"unknown factor dataset {name!r}; choose from {sorted(DATASETS)}")
    frames = []
    for fname in DATASETS[name]:
        payload = cached_get(session, cache, "french", BASE_URL + fname)
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            member = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
            text = zf.read(member).decode("latin-1")
        frames.append(parse_french_csv(text))
    out = pd.concat(frames, axis=1)
    out = out.loc[:, ~out.columns.duplicated()]
    return out.sort_index()
