# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Strategy specification. A backtest is fully described by one validated, hashable config object (YAML on disk,
JSON over the API), which is what makes stored results reproducible."""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SignalSpec(_Strict):
    kind: Literal["momentum", "risk_adjusted_momentum", "time_series_momentum", "constant"] = "momentum"
    lookback_days: int = Field(252, ge=2, le=2520, description="formation window, trading days")
    skip_days: int = Field(21, ge=0, le=252, description="most recent days excluded (short-term reversal)")

    @model_validator(mode="after")
    def _check(self) -> SignalSpec:
        if self.skip_days >= self.lookback_days:
            raise ValueError("skip_days must be smaller than lookback_days")
        return self


class PortfolioSpec(_Strict):
    rebalance: Literal["W", "M", "Q"] = "M"
    selection: Literal["quantile", "positive", "all"] = "quantile"
    long_quantile: float = Field(0.1, gt=0, le=1)
    short_quantile: float = Field(0.0, ge=0, lt=1, description="> 0 builds a dollar-neutral long/short book")
    weighting: Literal["equal", "inverse_vol"] = "equal"
    vol_window: int = Field(63, ge=5, le=504)
    max_weight: float | None = Field(None, gt=0, le=1)
    min_price: float | None = Field(5.0, ge=0, description="as-traded close filter, evaluated point-in-time")
    min_history_days: int = Field(252, ge=0)


class CostSpec(_Strict):
    commission_bps: float = Field(1.0, ge=0)
    spread_bps: float = Field(5.0, ge=0, description="half-spread + impact, paid per unit of turnover")
    borrow_bps_annual: float = Field(50.0, ge=0, description="charged daily on short exposure")

    @property
    def trading_bps(self) -> float:
        return self.commission_bps + self.spread_bps


class ExecutionSpec(_Strict):
    lag_days: int = Field(1, ge=0, le=10, description="trade this many days after the signal date")
    max_stale_days: int = Field(5, ge=0, le=60, description="forward-fill limit; longer gaps are treated as delisted")


class BacktestConfig(_Strict):
    name: str = "backtest"
    universe: str
    start: date | None = None
    end: date | None = None
    benchmark: str | None = None
    factor_dataset: str | None = None
    signal: SignalSpec = SignalSpec()
    portfolio: PortfolioSpec = PortfolioSpec()
    costs: CostSpec = CostSpec()
    execution: ExecutionSpec = ExecutionSpec()

    def config_hash(self) -> str:
        payload = self.model_dump(mode="json", exclude={"name"})
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]

    def with_overrides(self, overrides: dict[str, Any]) -> BacktestConfig:
        """Return a copy with dotted-path overrides applied, e.g. {"signal.lookback_days": 126}."""
        data = copy.deepcopy(self.model_dump(mode="json"))
        for path, value in overrides.items():
            node = data
            *parents, leaf = path.split(".")
            for p in parents:
                node = node[p]
            if leaf not in node:
                raise KeyError(f"unknown config field {path!r}")
            node[leaf] = value
        return BacktestConfig.model_validate(data)


def load_config(path: str | Path) -> BacktestConfig:
    with open(path) as fh:
        return BacktestConfig.model_validate(yaml.safe_load(fh))
