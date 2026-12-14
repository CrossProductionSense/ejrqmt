# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
PY ?= .venv/bin/python
INERTIA ?= .venv/bin/inertia

.PHONY: install test lint data synth backtests sweep regions serve docker-up

install:            ## create the virtualenv and install with dev extras
	python3 -m venv .venv && $(PY) -m pip install -U pip && $(PY) -m pip install -e ".[dev]"

test:               ## unit, integration and API tests (offline)
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tests

data:               ## factors, benchmarks and the point-in-time S&P 500 (network)
	$(INERTIA) ingest all

synth:              ## synthetic market with a planted momentum effect (offline)
	$(INERTIA) synth --dispersion 0.08

backtests:          ## the three S&P 500 strategies + look-ahead audit
	$(INERTIA) backtest configs/sp500_momentum.yaml
	$(INERTIA) backtest configs/sp500_momentum_long_short.yaml
	$(INERTIA) backtest configs/sp500_risk_adjusted_momentum.yaml
	$(INERTIA) audit configs/sp500_momentum.yaml

sweep:
	$(INERTIA) sweep configs/sp500_momentum.yaml --grid configs/sweep_sp500.yaml

regions:
	$(INERTIA) regions

serve:
	$(INERTIA) serve --reload

docker-up:
	docker compose up -d --build db api
