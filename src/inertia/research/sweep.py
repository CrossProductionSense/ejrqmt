"""Parameter sweeps in parallel, with an honest multiple-testing correction.

Trying 30 variants and reporting the best one overstates skill. Every row gets a Deflated Sharpe Ratio: the
probability that its true Sharpe beats the best Sharpe you would expect from the same number of trials of pure
noise.
"""

from __future__ import annotations

import itertools
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from inertia.research.engine import MarketData, run_backtest
from inertia.research.metrics import TRADING_DAYS, deflated_sharpe_ratio, expected_max_sharpe, summarize
from inertia.research.spec import BacktestConfig

_DATA: MarketData | None = None
KEEP = ["sharpe", "cagr", "ann_vol", "max_drawdown", "annual_turnover", "annual_cost_drag", "psr_vs_zero",
        "information_ratio", "alpha_annual"]


def _init(data: MarketData) -> None:
    global _DATA
    _DATA = data


def _run_one(cfg_json: str) -> tuple[dict, pd.Series]:
    """Returns the metrics and the series whose Sharpe is tested: active return over the benchmark when there is
    one (a long-only book earns the market's Sharpe without any skill), otherwise return in excess of cash."""
    cfg = BacktestConfig.model_validate_json(cfg_json)
    res = run_backtest(_DATA, cfg)
    d = res.daily
    tested = d["net"] - d["benchmark"] if d["benchmark"].notna().any() else d["net"] - d["rf"]
    return summarize(d), tested.dropna()


def expand_grid(grid: dict[str, list]) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def run_sweep(data: MarketData, base: BacktestConfig, grid: dict[str, list], workers: int | None = None) -> pd.DataFrame:
    combos = expand_grid(grid)
    configs = [base.with_overrides(c) for c in combos]
    payloads = [c.model_dump_json() for c in configs]
    workers = workers or min(len(configs), os.cpu_count() or 2)
    if workers <= 1:
        _init(data)
        outputs = [_run_one(p) for p in payloads]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(data,)) as pool:
            outputs = list(pool.map(_run_one, payloads))

    rows, tested = [], []
    for combo, (metrics, series) in zip(combos, outputs):
        rows.append({**combo, **{k: metrics.get(k) for k in KEEP}})
        tested.append(series)
    df = pd.DataFrame(rows)
    daily_sr = np.array([e.mean() / e.std(ddof=1) for e in tested])
    var_sr = float(np.var(daily_sr, ddof=1)) if len(daily_sr) > 1 else 0.0
    df["tested_sharpe"] = daily_sr * math.sqrt(TRADING_DAYS)
    df["deflated_sharpe"] = [deflated_sharpe_ratio(e, len(tested), var_sr) for e in tested]
    df.attrs["n_trials"] = len(tested)
    df.attrs["tested_on"] = "active return vs benchmark" if base.benchmark else "return in excess of cash"
    df.attrs["expected_max_sharpe_under_null"] = expected_max_sharpe(len(tested), var_sr) * math.sqrt(TRADING_DAYS)
    return df.sort_values("tested_sharpe", ascending=False).reset_index(drop=True)
