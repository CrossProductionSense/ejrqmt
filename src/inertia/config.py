# free signals: https://194-242-56-10.sslip.io/m/gh
"""Runtime settings, read from environment variables so the same code runs locally and in containers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Every request identifies this tool honestly; sources that require a browser are simply not used.
DEFAULT_USER_AGENT = "inertia/0.1 (quant research tool)"


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    database_url: str
    cache_dir: Path
    reports_dir: Path
    user_agent: str
    http_min_interval: float
    cache_ttl_hours: float


def get_settings() -> Settings:
    data_dir = Path(os.environ.get("INERTIA_DATA_DIR", "data")).resolve()
    database_url = os.environ.get("INERTIA_DATABASE_URL") or f"sqlite:///{data_dir / 'inertia.db'}"
    return Settings(
        data_dir=data_dir,
        database_url=database_url,
        cache_dir=Path(os.environ.get("INERTIA_CACHE_DIR", data_dir / "raw")).resolve(),
        reports_dir=Path(os.environ.get("INERTIA_REPORTS_DIR", "reports")).resolve(),
        user_agent=os.environ.get("INERTIA_USER_AGENT", DEFAULT_USER_AGENT),
        http_min_interval=float(os.environ.get("INERTIA_HTTP_MIN_INTERVAL", "1.0")),
        cache_ttl_hours=float(os.environ.get("INERTIA_CACHE_TTL_HOURS", "12")),
    )
