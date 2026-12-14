# free signals: https://194-242-56-10.sslip.io/m/gh
import pytest
from fastapi.testclient import TestClient

from inertia.api.app import create_app
from inertia.data.pipeline import generate_synthetic
from inertia.data.synthetic import SyntheticConfig

CONFIG = {
    "name": "api-test",
    "universe": "synthetic",
    "start": "2013-01-01",
    "factor_dataset": "synthetic",
    "signal": {"kind": "momentum", "lookback_days": 126, "skip_days": 5},
    "portfolio": {"long_quantile": 0.2, "short_quantile": 0.2, "min_price": 1.0},
}


@pytest.fixture
def client(engine):
    generate_synthetic(engine, SyntheticConfig(n_assets=40, start="2011-01-01", end="2016-12-31", alpha_dispersion=0.1))
    return TestClient(create_app(engine))


def test_health_and_reference_data(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/universes").json()[0]["universe"] == "synthetic"
    members = client.get("/universes/synthetic/members", params={"as_of": "2014-06-30"}).json()
    assert members["count"] > 0
    assert client.get("/universes/nope/members").status_code == 404
    secs = client.get("/securities", params={"universe": "synthetic", "limit": 5}).json()
    assert len(secs) == 5
    prices = client.get("/prices/SYN0001", params={"start": "2014-01-01", "end": "2014-01-31"}).json()
    assert prices["rows"] > 15
    assert client.get("/prices/NOPE").status_code == 404
    assert "Mkt-RF" in client.get("/factors/synthetic").json()["factors"]


def test_backtest_lifecycle(client):
    r = client.post("/backtests", json=CONFIG)
    assert r.status_code == 200, r.text
    body = r.json()
    run_id = body["run_id"]
    assert body["metrics"]["sharpe"] is not None
    assert len(body["config_hash"]) == 16
    assert client.get("/backtests").json()[0]["id"] == run_id
    assert client.get(f"/backtests/{run_id}").json()["config"]["name"] == "api-test"
    returns = client.get(f"/backtests/{run_id}/returns").json()["rows"]
    assert returns[-1]["wealth"] > 0
    w = client.get(f"/backtests/{run_id}/weights", params={"as_of": "2015-06-30"}).json()
    assert w["n"] > 0 and abs(sum(w["weights"].values())) < 1e-9
    assert client.get("/backtests/999").status_code == 404


def test_audit_endpoint_and_validation(client):
    assert client.post("/backtests/audit", json=CONFIG, params={"cutoffs": 2}).json()["passed"] is True
    bad = {**CONFIG, "signal": {"lookback_days": 10, "skip_days": 10}}
    assert client.post("/backtests", json=bad).status_code == 422
    unknown = {**CONFIG, "universe": "nowhere"}
    assert client.post("/backtests", json=unknown).status_code == 422


def test_quality_endpoint(client):
    q = client.get("/quality/synthetic").json()
    assert q["summary"]["securities"] == 40
    assert len(q["coverage_by_year"]) == 6
