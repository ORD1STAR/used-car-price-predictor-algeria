import pandas as pd
import pytest
from fastapi.testclient import TestClient

from carprice.api import create_app
from carprice.catalog import CATALOG
from carprice.cli import main
from carprice.model import PriceModel
from carprice.synth import generate_listings
from carprice.train import train


@pytest.fixture(scope="session")
def model_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("models") / "m.joblib"
    train(model_path=path)
    return path


@pytest.fixture()
def client(model_path):
    with TestClient(create_app(model_path)) as c:
        yield c


def test_synthetic_listings_are_plausible():
    df = generate_listings(500, seed=1)
    assert len(df) == 500
    assert df["price"].between(100_000, 20_000_000).all()
    assert df["year"].between(2001, 2026).all()
    assert all(m in CATALOG[b] for b, m in zip(df["brand"], df["model"], strict=True))


def test_synthetic_is_deterministic():
    assert generate_listings(50, seed=3).equals(generate_listings(50, seed=3))


def test_model_learns_depreciation(model_path):
    model = PriceModel.load(model_path)
    base = {
        "brand": "Renault",
        "model": "Clio 4",
        "mileage": 80_000,
        "wilaya": "Alger",
        "fuel": "essence",
        "gearbox": "manuelle",
    }
    new, old = model.predict(pd.DataFrame([{**base, "year": 2022}, {**base, "year": 2012}]))
    assert new > old


def test_train_reports_reasonable_error(tmp_path):
    metrics = train(model_path=tmp_path / "m.joblib")
    assert metrics["val_mape"] < 0.15


def test_meta_endpoint(client):
    meta = client.get("/meta").json()
    assert "Clio 4" in meta["brands"]["Renault"]
    assert "Alger" in meta["wilayas"] and len(meta["wilayas"]) == 58


def test_predict_endpoint(client):
    resp = client.post(
        "/predict",
        json={"brand": "Peugeot", "model": "208", "year": 2019, "mileage": 70000, "wilaya": "Oran"},
    )
    assert resp.status_code == 200
    assert 500_000 < resp.json()["predicted_price"] < 6_000_000


def test_predict_returns_range_and_verdict(client):
    car = {"brand": "Kia", "model": "Rio", "year": 2016, "mileage": 110000, "wilaya": "Alger"}
    plain = client.post("/predict", json=car).json()
    assert plain["low"] <= plain["predicted_price"] <= plain["high"]
    assert plain["verdict"] is None
    expensive = client.post("/predict", json={**car, "price": plain["high"] * 2}).json()
    assert expensive["verdict"]["label"] == "overpriced"
    assert expensive["verdict"]["gap"] > 0.15


def test_predict_rejects_unknown_model(client):
    resp = client.post(
        "/predict",
        json={"brand": "Peugeot", "model": "Golf 7", "year": 2019, "mileage": 1, "wilaya": "Oran"},
    )
    assert resp.status_code == 422


def test_index_and_static(client):
    assert "Estimation du prix" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200


def test_cli_generate_and_train(tmp_path):
    csv = tmp_path / "l.csv"
    assert main(["generate", "--out", str(csv), "-n", "400"]) == 0
    assert main(["train", "--data", str(csv), "--model", str(tmp_path / "m.joblib")]) == 0


def test_predict_returns_top_factors(client):
    car = {"brand": "Kia", "model": "Rio", "year": 2008, "mileage": 250000, "wilaya": "Alger"}
    factors = client.post("/predict", json=car).json()["factors"]
    assert 1 <= len(factors) <= 5
    assert {"feature", "label", "impact_da"} <= set(factors[0])


def test_similar_endpoint(client):
    resp = client.get(
        "/similar", params={"brand": "Renault", "model": "Clio 4", "year": 2018, "mileage": 90000}
    )
    body = resp.json()
    assert resp.status_code == 200
    assert body["level"] == "model"
    assert 1 <= len(body["listings"]) <= 20
    assert "phone_hash" not in body["listings"][0]
    assert (
        client.get(
            "/similar", params={"brand": "Kia", "model": "Rio", "year": 1900, "mileage": 1}
        ).status_code
        == 422
    )
