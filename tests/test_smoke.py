from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_sectors():
    r = client.get("/sectors")
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body, list)
    assert len(body) >= 10


def test_forecast_endpoint():
    r = client.get("/forecast/Information%20Technology", params={"horizon": 6})
    assert r.status_code == 200
    body = r.json()
    assert body["sector"] == "Information Technology"
    assert isinstance(body["history"], list)
    assert isinstance(body["forecast"], list)
    assert len(body["forecast"]) == 6
    for p in body["forecast"]:
        assert p["lower"] <= p["yhat"] <= p["upper"]


def test_synthetic_panel_shape():
    from demand_forecast.data import SECTORS, make_panel

    df = make_panel()
    assert len(df) == 60 * len(SECTORS)
    expected = {
        "month", "sector", "openings", "hires", "separations",
        "postings_count", "unemployment_rate",
    }
    assert expected.issubset(set(df.columns))
    assert df["openings"].min() >= 0
