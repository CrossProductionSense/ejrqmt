# free signals: https://194-242-56-10.sslip.io/m/gh
"""US daily prices, splits and dividends from the public `defeatbeta/yahoo-finance-data` dataset on Hugging Face.

The dataset (ODC-By 1.0) republishes Yahoo Finance chart data as Parquet and is refreshed regularly; its
`spec.json` lists the last-update time and SHA-256 of every file. `sync()` uses that manifest to download only
files that changed, and verifies each download against the published hash before swapping it in.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from inertia.data.adjustments import PriceHistory, build_history, parse_split_factor
from inertia.data.http import PoliteSession

REPO_URL = "https://huggingface.co/datasets/defeatbeta/yahoo-finance-data/resolve/main/"
FILES = {
    "prices": "US/stock_prices.parquet",
    "splits": "US/stock_split_events.parquet",
    "dividends": "US/stock_dividend_events.parquet",
    "profile": "US/stock_profile.parquet",
}
ATTRIBUTION = (
    "Price, split and dividend data: defeatbeta/yahoo-finance-data on Hugging Face (ODC-By 1.0), "
    "originally sourced from Yahoo Finance."
)


class IntegrityError(RuntimeError):
    pass


def to_vendor_symbol(ticker: str) -> str:
    """BRK.B -> BRK-B (Yahoo convention for share classes)."""
    return ticker.strip().upper().replace(".", "-")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class DefeatBetaSource:
    def __init__(self, session: PoliteSession, root: Path):
        self.session = session
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.last_meta: dict[str, dict] = {}

    def _local(self, key: str) -> Path:
        return self.root / Path(FILES[key]).name

    # ---- sync -------------------------------------------------------------------------------------------------
    def fetch_spec(self) -> dict:
        resp = self.session.get(REPO_URL + "spec.json")
        resp.raise_for_status()
        return resp.json()

    def sync(self, keys=("prices", "splits", "dividends", "profile")) -> dict:
        spec = self.fetch_spec()
        manifest_path = self.root / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        status = {}
        for key in keys:
            remote = FILES[key]
            path = self._local(key)
            expected = spec.get("hashes", {}).get(remote)
            updated = spec.get("files", {}).get(remote)
            known = manifest.get(remote, {})
            if path.exists() and known.get("sha256") == expected and expected:
                status[key] = "unchanged"
                continue
            if path.exists() and expected and _sha256(path) == expected:  # present from an earlier run
                manifest[remote] = {"sha256": expected, "updated": updated}
                status[key] = "verified"
                continue
            self._download(REPO_URL + "data/" + remote, path, expected)
            manifest[remote] = {"sha256": expected, "updated": updated}
            status[key] = "downloaded"
        manifest_path.write_text(json.dumps(manifest, indent=2))
        return {"files": status, "vendor_updated": spec.get("files", {}).get(FILES["prices"])}

    def _download(self, url: str, dest: Path, expected_sha: str | None) -> None:
        tmp = dest.with_suffix(dest.suffix + ".part")
        self.session.download(url, tmp)
        if expected_sha:
            got = _sha256(tmp)
            if got != expected_sha:
                tmp.unlink(missing_ok=True)
                raise IntegrityError(f"{dest.name}: sha256 {got[:12]} does not match published {expected_sha[:12]}")
        tmp.replace(dest)

    # ---- read -------------------------------------------------------------------------------------------------
    def available_symbols(self) -> set[str]:
        table = pq.read_table(self._local("prices"), columns=["symbol"])
        return set(table.column("symbol").unique().to_pylist())

    def _read(self, key: str, symbols: list[str], columns: list[str]) -> pd.DataFrame:
        table = pq.read_table(self._local(key), columns=columns, filters=[("symbol", "in", symbols)])
        return table.to_pandas()

    def histories(self, tickers: list[str], start: str | pd.Timestamp | None = None) -> dict[str, PriceHistory]:
        """Return {our ticker: PriceHistory}; tickers the dataset does not carry are simply absent."""
        vendor = {to_vendor_symbol(t): t for t in tickers}
        symbols = sorted(vendor)
        bars = self._read("prices", symbols, ["symbol", "report_date", "open", "high", "low", "close", "volume"])
        splits = self._read("splits", symbols, ["symbol", "report_date", "split_factor"])
        divs = self._read("dividends", symbols, ["symbol", "report_date", "amount"])
        for df in (bars, splits, divs):
            df["date"] = pd.to_datetime(df["report_date"], errors="coerce")
        for c in ("open", "high", "low", "close", "volume"):
            bars[c] = pd.to_numeric(bars[c], errors="coerce").astype(float)
        if start is not None:
            bars = bars[bars["date"] >= pd.Timestamp(start)]
        splits["ratio"] = splits["split_factor"].map(parse_split_factor)
        divs["amount"] = pd.to_numeric(divs["amount"], errors="coerce").astype(float)

        split_g = {s: g.set_index("date")["ratio"] for s, g in splits.groupby("symbol")}
        div_g = {s: g.set_index("date")["amount"] for s, g in divs.groupby("symbol")}
        out = {}
        for sym, g in bars.groupby("symbol"):
            frame = g.set_index("date")[["open", "high", "low", "close", "volume"]]
            hist = build_history(vendor[sym], frame, split_g.get(sym), div_g.get(sym), {"vendor_symbol": sym})
            if not hist.empty:
                out[vendor[sym]] = hist
        self.last_meta = {t: h.meta for t, h in out.items()}
        return out

    def profiles(self, tickers: list[str]) -> pd.DataFrame:
        vendor = {to_vendor_symbol(t): t for t in tickers}
        df = self._read("profile", sorted(vendor), ["symbol", "sector", "industry", "country"])
        df["ticker"] = df["symbol"].map(vendor)
        return df.drop_duplicates("ticker").set_index("ticker")
