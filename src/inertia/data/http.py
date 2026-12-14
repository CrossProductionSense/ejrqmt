# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""HTTP plumbing shared by the scrapers: global rate limit, retries with backoff, and a raw-response cache.

The cache is the "bronze" layer of the pipeline: every payload is written to disk before parsing, so parsers can be
re-run (or debugged) without hitting the source again.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import threading
import time
from pathlib import Path
from typing import Any

import requests

log = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}


class FetchError(RuntimeError):
    pass


class PoliteSession:
    """requests.Session wrapper with a process-wide minimum interval between requests and retry/backoff."""

    def __init__(
        self,
        user_agent: str,
        min_interval: float = 0.25,
        max_retries: int = 5,
        backoff: float = 1.5,
        timeout: float = 30.0,
    ):
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": user_agent, "Accept": "*/*"})
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.backoff = backoff
        self.timeout = timeout
        self._lock = threading.Lock()
        self._last = 0.0
        self.requests_made = 0

    def _throttle(self) -> None:
        with self._lock:
            wait = self._last + self.min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            self.requests_made += 1

    def get(self, url: str, params: dict[str, Any] | None = None) -> requests.Response:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                resp = self._session.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as exc:  # connection reset, timeout, DNS
                last_exc = exc
                resp = None
            if resp is not None and resp.status_code not in RETRY_STATUS:
                return resp
            if attempt == self.max_retries:
                break
            retry_after = resp.headers.get("Retry-After") if resp is not None else None
            delay = float(retry_after) if retry_after and retry_after.isdigit() else self.backoff**attempt
            delay += random.uniform(0, 0.5)
            status = resp.status_code if resp is not None else type(last_exc).__name__
            log.debug("retrying %s in %.1fs (%s)", url, delay, status)
            time.sleep(delay)
        if resp is not None:
            return resp  # caller decides how to handle the final status
        raise FetchError(f"GET {url} failed: {last_exc}")


    def download(self, url: str, dest: Path, chunk: int = 1 << 20) -> int:
        """Stream a (possibly large) file to `dest`; returns bytes written."""
        self._throttle()
        written = 0
        with self._session.get(url, stream=True, timeout=self.timeout) as resp:
            if resp.status_code != 200:
                raise FetchError(f"GET {url} -> HTTP {resp.status_code}")
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as fh:
                for block in resp.iter_content(chunk_size=chunk):
                    fh.write(block)
                    written += len(block)
        expected = resp.headers.get("Content-Length")
        if expected and int(expected) != written:
            raise FetchError(f"{url}: expected {expected} bytes, got {written}")
        return written


class RawCache:
    """Content cache keyed by URL + params, with a time-to-live."""

    def __init__(self, root: Path, ttl_hours: float = 12.0):
        self.root = Path(root)
        self.ttl = ttl_hours * 3600

    def _path(self, namespace: str, url: str, params: dict | None) -> Path:
        key = hashlib.sha1((url + json.dumps(params or {}, sort_keys=True)).encode()).hexdigest()[:20]
        return self.root / namespace / f"{key}.bin"

    def get(self, namespace: str, url: str, params: dict | None = None) -> bytes | None:
        p = self._path(namespace, url, params)
        if p.exists() and (self.ttl <= 0 or time.time() - p.stat().st_mtime < self.ttl):
            return p.read_bytes()
        return None

    def put(self, namespace: str, url: str, params: dict | None, payload: bytes) -> None:
        p = self._path(namespace, url, params)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(payload)
        tmp.replace(p)


def cached_get(
    session: PoliteSession, cache: RawCache | None, namespace: str, url: str, params: dict | None = None
) -> bytes:
    if cache is not None:
        hit = cache.get(namespace, url, params)
        if hit is not None:
            return hit
    resp = session.get(url, params=params)
    if resp.status_code != 200:
        raise FetchError(f"GET {resp.url} -> HTTP {resp.status_code}")
    if cache is not None:
        cache.put(namespace, url, params, resp.content)
    return resp.content
