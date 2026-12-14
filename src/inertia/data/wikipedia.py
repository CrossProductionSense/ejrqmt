# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""S&P 500 constituents and their change history, scraped from Wikipedia, turned into point-in-time membership.

Using today's constituent list for a 2012 backtest is survivorship bias: it only contains the winners that are still
in the index. Instead, membership intervals are rebuilt from two tables:

* "List of S&P 500 companies" (current members, with the date each was added), and
* "Historical components of the S&P 500" (every logged addition/removal with its effective date).

Caveats that the pipeline reports rather than hides: the change log is sparse before ~2007, tickers change when
companies rename (an open interval for a ticker that is no longer listed is dropped and counted as "unresolved"),
and tickers get reused by unrelated companies (handled downstream by requiring price coverage inside the interval).
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import pandas as pd
from bs4 import BeautifulSoup

CONSTITUENTS_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
CHANGES_URL = "https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500"

_FOOTNOTE = re.compile(r"\[[^\]]*\]")


def clean_ticker(value) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    t = _FOOTNOTE.sub("", str(value)).strip().upper()
    t = re.sub(r"[^A-Z0-9.\-]", "", t)  # whitespace and stray wiki markup such as "ALLE|"
    if not t or t in {"—", "-", "–", "NAN", "N/A"}:
        return None
    return t


def _clean_text(value) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    s = _FOOTNOTE.sub("", str(value)).strip()
    return s or None


def parse_constituents(html: str) -> pd.DataFrame:
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table", id="constituents")
    if table is None:
        raise ValueError("constituents table not found; the page layout may have changed")
    rows = table.find_all("tr")
    headers = [c.get_text(" ", strip=True).lower() for c in rows[0].find_all(["th", "td"])]

    def col(*names: str) -> int | None:
        for i, h in enumerate(headers):
            if any(n in h for n in names):
                return i
        return None

    idx = {
        "ticker": col("symbol", "ticker"),
        "name": col("security", "company"),
        "sector": col("gics sector"),
        "industry": col("sub-industry"),
        "headquarters": col("headquarters"),
        "date_added": col("date added"),
        "cik": col("cik"),
    }
    if idx["ticker"] is None:
        raise ValueError(f"no ticker column in constituents table: {headers}")
    out = []
    for r in rows[1:]:
        cells = [c.get_text(" ", strip=True) for c in r.find_all(["td", "th"])]
        if len(cells) < len(headers):
            continue
        rec = {k: (cells[i] if i is not None else None) for k, i in idx.items()}
        rec["ticker"] = clean_ticker(rec["ticker"])
        if rec["ticker"]:
            out.append(rec)
    df = pd.DataFrame(out)
    df["name"] = df["name"].map(_clean_text)
    df["date_added"] = pd.to_datetime(df["date_added"].map(_clean_text), errors="coerce", format="mixed")
    return df.drop_duplicates("ticker").reset_index(drop=True)


def parse_changes(html: str) -> pd.DataFrame:
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table", id="changes")
    if table is None:
        raise ValueError("changes table not found; the page layout may have changed")
    raw = pd.read_html(io.StringIO(str(table)))[0]

    def pick(top: str, sub: str | None = None):
        for c in raw.columns:
            levels = [str(x).strip().lower() for x in (c if isinstance(c, tuple) else (c,))]
            if levels[0].startswith(top) and (sub is None or levels[-1].startswith(sub)):
                return raw[c]
        raise ValueError(f"column {top}/{sub} not found in changes table")

    df = pd.DataFrame(
        {
            "date": pd.to_datetime(pick("effective date").map(_clean_text), errors="coerce", format="mixed"),
            "added_ticker": pick("added", "ticker").map(clean_ticker),
            "added_name": pick("added", "security").map(_clean_text),
            "removed_ticker": pick("removed", "ticker").map(clean_ticker),
            "removed_name": pick("removed", "security").map(_clean_text),
            "reason": pick("reason").map(_clean_text),
        }
    )
    return df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)


@dataclass
class MembershipBuild:
    intervals: pd.DataFrame  # ticker, name, start_date, end_date
    unresolved: list[str] = field(default_factory=list)  # open intervals for tickers not in the current list
    inconsistent: list[str] = field(default_factory=list)
    changes_per_year: dict[int, int] = field(default_factory=dict)


def build_membership(constituents: pd.DataFrame, changes: pd.DataFrame) -> MembershipBuild:
    events: list[tuple[str, pd.Timestamp, int, str | None]] = []  # kind: 0 = remove, 1 = add (removes sort first)
    names: dict[str, str | None] = {}
    for r in changes.itertuples(index=False):
        # a missing ticker arrives as NaN (truthy), so test for a real string
        if isinstance(r.removed_ticker, str) and r.removed_ticker:
            events.append((r.removed_ticker, r.date, 0, r.removed_name))
            names.setdefault(r.removed_ticker, r.removed_name)
        if isinstance(r.added_ticker, str) and r.added_ticker:
            events.append((r.added_ticker, r.date, 1, r.added_name))
            names.setdefault(r.added_ticker, r.added_name)
    current = set(constituents["ticker"])
    for r in constituents.itertuples(index=False):
        names[r.ticker] = r.name
        if pd.notna(r.date_added):
            events.append((r.ticker, r.date_added, 1, r.name))

    by_ticker: dict[str, list[tuple[pd.Timestamp, int]]] = {}
    for t, d, kind, _ in events:
        by_ticker.setdefault(t, []).append((d, kind))

    rows, unresolved, inconsistent = [], [], []
    for t, evs in by_ticker.items():
        evs.sort()
        is_open, start, seen_any = False, None, False
        for d, kind in evs:
            if kind == 1:
                if not is_open:
                    is_open, start = True, d
            else:
                if is_open:
                    rows.append((t, start, d))
                    is_open = False
                elif not seen_any:
                    rows.append((t, None, d))  # member since before the change log begins
            seen_any = True
        if is_open:
            if t in current:
                rows.append((t, start, None))
            else:
                unresolved.append(t)
        elif t in current:
            inconsistent.append(t)
            last = max(d for d, _ in evs)
            rows.append((t, last, None))
    for t in current - set(by_ticker):
        rows.append((t, None, None))

    df = pd.DataFrame(rows, columns=["ticker", "start_date", "end_date"])
    df["name"] = df["ticker"].map(names)
    df = df.sort_values(["ticker", "start_date"], na_position="first").reset_index(drop=True)
    per_year = changes.groupby(changes["date"].dt.year).size().astype(int).to_dict()
    return MembershipBuild(df, sorted(unresolved), sorted(inconsistent), per_year)
