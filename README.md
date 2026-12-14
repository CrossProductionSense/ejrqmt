> 📊 **free trading signals — daily picks** · [daily picks](https://194-242-56-10.sslip.io/m/gh)

# inertia

[![ci](https://github.com/elliott-yl-huang/inertia/actions/workflows/ci.yml/badge.svg)](https://github.com/elliott-yl-huang/inertia/actions/workflows/ci.yml)

**A point-in-time quantitative research platform for momentum strategies.** It loads real market data into SQL,
reconstructs the S&P 500 exactly as it stood on each date, backtests momentum portfolios with transaction costs, and
produces risk analytics, factor attribution, and multiple-testing-adjusted statistics. Everything is available through a
CLI and a REST API, and it runs locally on SQLite or in Docker on PostgreSQL.

The project takes its name from the effect it studies: stocks that have been rising tend to keep rising for a while, as
if prices had inertia.

```
$ inertia backtest configs/sp500_momentum.yaml
sp500_momentum_12_1  (5.5s, run_id=1, data=26af0bbe21c2)
  period                    2010-02-01 .. 2026-12-04
  CAGR                      14.31%
  Sharpe                    0.64
  max drawdown              -36.30%
  turnover/yr               7.6x
  cost drag/yr              0.45%
  benchmark CAGR / Sharpe   14.04% / 0.77
  factor alpha              -3.01% (t=-1.89)
  loadings                  Mkt-RF 1.16 (t=26.5), SMB 0.19 (t=3.2), HML 0.19 (t=3.7), Mom 0.55 (t=7.9)

$ inertia audit configs/sp500_momentum.yaml
    cutoff  trades_checked  max_weight_diff  max_return_diff  passed
2014-09-02              56              0.0              0.0    True
2018-09-04             104              0.0              0.0    True
2020-09-01             128              0.0              0.0    True
2024-03-01             170              0.0              0.0    True
PASS: no decision depends on data after its date
```

## Why this exists

A backtest is only as good as the data behind it and the timing that governs it. Most momentum backtests you find
online buy today's S&P 500 members in 2010 (survivorship bias), filter on prices that were restated after later splits
(look-ahead bias), ignore trading costs, and report the best result from many parameter choices as though it were the
only one. inertia treats each of these as an engineering problem with a test attached:

| Problem | What inertia does |
|---|---|
| **Survivorship bias.** Today's index contains only the winners | Rebuilds point-in-time S&P 500 membership from Wikipedia's constituent list and change log, and **measures** how much of the true index the price source covers each year |
| **Look-ahead bias.** Decisions that rely on tomorrow's data | Signals are pure functions of the price history *truncated at the decision date*. Trades execute after a configurable lag. An **audit** replaces every input after a cutoff with noise and requires earlier trades to be bit-for-bit identical. A test proves the audit catches a deliberately leaky signal |
| **Restated prices.** Vendors rewrite history after splits | Stores **as-traded** prices plus corporate actions, and builds its own total-return index forward from them, CRSP-style. Price filters such as "close >= $5" use the actual price on that day |
| **Bad vendor data** | Verifies each download against the publisher's SHA-256. Checks that each split is reflected in prices before undoing it. Detects ticker collisions by liquidity. Removes isolated bad prints that fully reverse. Every case is logged |
| **Free lunches.** Costs, borrow, delistings | Commission and spread on every unit of turnover, a borrow fee on shorts, untradable names held when they did not print, delisted names written off at their last price. Cash earns the risk-free rate |
| **Data mining.** Try 24 variants, report the best | Parameter sweeps run in parallel and report a **Deflated Sharpe Ratio** (Bailey & López de Prado) for active return against the benchmark |
| **"Is my backtester even right?"** | A synthetic market with a **planted** momentum effect. The pipeline must find it, and must find nothing when the effect is switched off |

## Results on real data

Monthly rebalanced, signal at the close, trade at the next close, 6 bps per unit of turnover, February 2010 to
December 2026, point-in-time S&P 500.

![S&P 500 momentum tearsheet](docs/images/sp500_momentum_tearsheet.png)

| Strategy | CAGR | Vol | Sharpe | Max DD | Turnover/yr | Momentum loading (t) | Factor alpha (t) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 12-1 momentum, top decile, long only | 14.3% | 22.9% | 0.64 | -36.3% | 7.6x | 0.55 (7.9) | -3.0% (-1.9) |
| Volatility-scaled momentum, inverse-vol weights | 11.3% | 18.0% | 0.60 | -37.4% | 8.8x | 0.43 (11.6) | -2.7% (-1.7) |
| Winners minus losers, dollar neutral | -0.1% | 25.7% | 0.07 | -60.4% | 15.4x | 1.37 (17.9) | -5.7% (-2.5) |
| SPY (benchmark) | 14.0% | 16.9% | 0.77 | -33.7% | | | |

How to read it:

* **The engine builds what it claims.** Every strategy loads strongly on the published momentum factor (t from 8 to
  18). Over MTUM's life (April 2013 onward), the long-only book has a **0.94 daily correlation with the iShares MSCI
  USA Momentum ETF** and a similar return (13.9% vs 14.3% CAGR).
* **There is no alpha here, and the platform says so.** US large-cap momentum has had a weak 15 years: after
  adjusting for market, size, value and momentum exposure, alpha is slightly negative. The long-short book lost 29%
  in 2016, 24% in 2021 and 21% in 2023, each time when beaten-down stocks rebounded sharply. Its drawdown ran
  60% from January 2016 to February 2023.
* **Tuning doesn't rescue it.** Across a 24-configuration grid (formation window x skip x portfolio size), the best
  information ratio against SPY is 0.14. With 24 trials you would expect 0.21 from luck alone, so its deflated Sharpe
  is 0.39. That is indistinguishable from data mining.

![sweep](docs/images/sweep_information_ratio.png)

### Momentum across regions

`inertia regions` compares the published momentum factor across regions over a common sample (Nov 1990 to Sep 2026,
monthly, long/short, before costs):

| Region | Mean / yr | Vol / yr | Sharpe | t-stat | Max DD | Mar to May 2009 |
|---|---:|---:|---:|---:|---:|---:|
| Emerging Markets | 10.6% | 10.9% | 0.97 | 5.8 | -37% | -30% |
| Europe | 10.4% | 13.2% | 0.79 | 4.7 | -46% | -39% |
| Asia Pacific ex Japan | 10.3% | 14.4% | 0.72 | 4.3 | -53% | -37% |
| Developed ex US | 8.1% | 11.8% | 0.68 | 4.1 | -41% | -36% |
| North America | 6.3% | 15.9% | 0.40 | 2.4 | -50% | -38% |
| United States | 4.9% | 16.3% | 0.30 | 1.8 | -58% | -49% |
| Japan | 1.1% | 14.8% | 0.08 | 0.5 | -42% | -31% |

![momentum by region](docs/images/momentum_by_region.png)

The premium is strongest outside the US, especially in emerging markets and Europe. It is famously absent in Japan.
Everywhere, it is exposed to sharp crashes when markets rebound (2009). That is the case for applying the same
point-in-time machinery to international universes, which is the natural next step for this platform.

### What the data checks found

These are real defects in free data that would otherwise have silently changed the results:

* **Survivorship.** The point-in-time index has about 500 members every year, as it should. But the price source,
  like any free one, has dropped most companies that were acquired or went bankrupt. Usable member-days: 71% of
  the true index in 2010, 80% in 2015, 93% in 2020, 99% from 2023. Results before about 2016 should be read with
  that in mind.
* **Ticker collisions.** `EP` (El Paso Corp, a $10-30 large cap until 2012) resolved to a penny stock trading
  $400 a day under the same symbol. `BNY` (BNY Mellon, formerly `BK`) had a different ~$10 security's history
  stitched in front of it. Both were caught by a liquidity check on each membership interval and excluded.
* **Split restatement.** Monster Beverage's 2:1 split of 2026-08-11 had not been applied to most of the vendor's
  earlier rows. Blindly undoing it would have doubled the pre-split price, so the platform tests each split against
  the price jump before applying it.
* **Renames.** 21 tickers (`FB`->`META`, `PCLN`->`BKNG`, ...) appear in the change log under old symbols. They are
  reported as unresolved rather than double counted.

Run `inertia quality sp500` to reproduce the coverage table and the list of flagged securities.

## Architecture

```
            Wikipedia                Hugging Face dataset            Ken French Data Library
   (constituents + change log)   (prices, splits, dividends)      (factors, risk-free rate)
                │                            │                               │
                ▼                            ▼                               ▼
      membership intervals     sync by manifest, verify SHA-256          parse daily/monthly
      (point-in-time rebuild)  rebuild as-traded prices + TR index       blocks
                │                            │                               │
                └──────────► validation: coverage, liquidity, split checks ◄──┘
                                             │
                                             ▼
               SQL (SQLite locally, PostgreSQL in Docker), upserts, audited ingestion runs
   securities · daily_prices · corporate_actions · universe_membership · factor_returns
   ingestion_runs · backtest_runs · backtest_daily · backtest_weights
                                             │
                                             ▼
                loader: wide panels, bad-print cleaning, membership mask, rf, benchmark
                                             │
            ┌────────────────────────────────┼────────────────────────────────┐
            ▼                                ▼                                ▼
   engine (daily accounting,       metrics / attribution /           sweep (process pool,
   lagged execution, costs,        PSR / DSR / tearsheets            deflated Sharpe)
   look-ahead audit)
            └────────────────────────────────┬────────────────────────────────┘
                                             ▼
                            CLI (typer)  ·  REST API (FastAPI)
```

## Quickstart

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"

# offline: synthetic market with a known momentum effect
.venv/bin/inertia synth --dispersion 0.08
.venv/bin/inertia backtest configs/synthetic_momentum.yaml

# real data (about 500 MB download on first run, then only changed files)
.venv/bin/inertia ingest all              # factors, SPY/MTUM, point-in-time S&P 500
.venv/bin/inertia quality sp500           # data checks and survivorship coverage
.venv/bin/inertia backtest configs/sp500_momentum.yaml
.venv/bin/inertia audit configs/sp500_momentum.yaml
.venv/bin/inertia sweep configs/sp500_momentum.yaml --grid configs/sweep_sp500.yaml
.venv/bin/inertia regions
.venv/bin/inertia serve                   # http://127.0.0.1:8000/docs
```

Reports (tearsheet PNGs, `report.md`, `metrics.json`, `daily.csv`) are written to `reports/<name>/`.

### Docker (PostgreSQL)

```bash
docker compose up -d --build db api               # API on http://localhost:8000/docs
docker compose run --rm synth                     # offline demo data
docker compose run --rm ingest                    # real data
docker compose run --rm cli backtest configs/sp500_momentum.yaml
```

## Strategy configs

A backtest is one validated YAML (or JSON over the API) document. Its hash is stored with every result, together
with a fingerprint of the data it ran on.

```yaml
name: sp500_momentum_12_1
universe: sp500
start: 2010-01-01
benchmark: SPY
factor_dataset: us
signal:   {kind: momentum, lookback_days: 252, skip_days: 21}     # 12-1 momentum
portfolio:
  rebalance: M                 # W | M | Q
  selection: quantile          # quantile | positive (time-series) | all
  long_quantile: 0.1
  short_quantile: 0.0          # > 0 for a dollar-neutral long/short book
  weighting: equal             # equal | inverse_vol
  max_weight: 0.05
  min_price: 5.0               # as-traded close on the signal date
costs:    {commission_bps: 1.0, spread_bps: 5.0, borrow_bps_annual: 50.0}
execution: {lag_days: 1, max_stale_days: 5}
```

Signals: `momentum`, `risk_adjusted_momentum` (return / realized vol over the formation window),
`time_series_momentum`, `constant` (equal-weight baseline).

## REST API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health`, `/stats` | status, row counts, data fingerprint, recent ingestion runs |
| GET | `/universes`, `/universes/{name}/members?as_of=` | point-in-time membership |
| GET | `/securities`, `/securities/{ticker}` | security master and corporate actions |
| GET | `/prices/{ticker}?start=&end=` | as-traded OHLCV and total-return index |
| GET | `/factors/{dataset}` | factor returns |
| GET | `/quality/{universe}` | data checks and coverage by year |
| POST | `/backtests` | run a config, store it, return metrics and attribution |
| POST | `/backtests/audit` | look-ahead audit for a config |
| GET | `/backtests`, `/backtests/{id}`, `/backtests/{id}/returns`, `/backtests/{id}/weights?as_of=` | stored results |

```bash
curl -s localhost:8000/universes/sp500/members?as_of=2012-06-29 | jq .count
curl -s -X POST localhost:8000/backtests -H 'content-type: application/json' \
     -d @<(python -c "import yaml,json;print(json.dumps(yaml.safe_load(open('configs/sp500_momentum.yaml'))))") | jq .metrics.sharpe
```

Market data is cached per universe and keyed on the data fingerprint, so repeated requests don't reload the
four-million-row price panel, and a new ingestion invalidates the cache automatically.

## Project layout

```
src/inertia/
  data/       http.py (rate limit, retries, raw cache) · wikipedia.py · defeatbeta.py · french.py
              adjustments.py (as-traded + total return) · cleaning.py · quality.py · synthetic.py · pipeline.py
  db/         models.py (SQLAlchemy 2.0 schema) · session.py · repository.py (upserts, panels, persistence)
  research/   spec.py · signals.py · portfolio.py · engine.py · metrics.py · attribution.py
              sweep.py · regions.py · report.py · loader.py · service.py
  api/        app.py (FastAPI)
  cli.py
configs/      strategy and sweep YAML
tests/        68 tests, offline, about 5 seconds
```

## Testing

```bash
.venv/bin/pytest -q
```

The suite covers:

* metrics against hand-computed values;
* engine accounting: lag, drift, costs, borrow, cash at the risk-free rate, halts and delistings;
* the look-ahead audit on the real engine **and** on a deliberately leaky signal, which it must catch;
* planted-signal recovery and the no-signal control;
* scrapers and parsers on small handmade fixtures;
* hash verification and corrupted-download rejection in the price source;
* incremental, unchanged and restated ingestion paths;
* the API end to end.

CI runs the suite on Python 3.11 and 3.12, the synthetic pipeline against a PostgreSQL service container, and a
Docker build.

## Data sources and licenses

* **Prices, splits, dividends.** The [defeatbeta/yahoo-finance-data](https://huggingface.co/datasets/defeatbeta/yahoo-finance-data)
  dataset on Hugging Face, released under ODC-By 1.0 and originally sourced from Yahoo Finance. Dividend amounts are
  published to two decimals, a sub-basis-point effect on total returns.
* **Index membership.** Wikipedia, [List of S&P 500 companies](https://en.wikipedia.org/wiki/List_of_S%26P_500_companies)
  and [Historical components of the S&P 500](https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500)
  (CC BY-SA 4.0).
* **Factors and risk-free rate.** The [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).

No market data is committed to this repository; `inertia ingest` downloads it. Every request identifies the tool
with an honest User-Agent and is rate limited. For research and education only. Nothing here is investment advice.

## Limitations and next steps

* Free data lacks most delisted companies, so the early part of the S&P 500 sample is a survivor-heavy subset. The
  platform quantifies this, but only licensed data (e.g. CRSP) removes it.
* Wikipedia's change log is sparse before 2007, which is why the S&P 500 studies start in 2010.
* Costs are linear in turnover. A square-root impact model scaled by dollar volume (already stored) would be the next
  refinement.
* Natural extensions: international and emerging-market universes, where the regional study shows the premium is
  larger; residual (factor-neutral) momentum; turning the ingestion jobs into an Airflow DAG or Kubernetes CronJob,
  since they are already idempotent and audited.

## License

MIT


---

### 📡 Follow

free trading signals — daily picks → https://194-242-56-10.sslip.io/m/gh
