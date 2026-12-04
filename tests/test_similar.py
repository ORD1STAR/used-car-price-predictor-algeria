import pandas as pd

from carprice.similar import PUBLIC_COLUMNS, SimilarIndex
from carprice.synth import generate_listings


def test_same_model_and_closest_first():
    df = generate_listings(3000, seed=15).assign(phone_hash="secret", description="x")
    nearest, level = SimilarIndex(df).query("Renault", "Clio 4", 2018, 90_000, "essence")
    assert level == "model"
    assert len(nearest) == 20
    assert (nearest["model"] == "Clio 4").all()
    assert nearest["distance"].is_monotonic_increasing
    assert not {"phone_hash", "description", "title"} & set(nearest.columns)
    assert set(nearest.columns) == {*PUBLIC_COLUMNS, "distance"}


def test_falls_back_to_brand_when_model_is_rare():
    rows = [
        {
            "brand": "Kia",
            "model": "Rio",
            "year": 2015 + i % 5,
            "mileage": 50_000 + i * 1000,
            "fuel": "essence",
            "gearbox": "manuelle",
            "wilaya": "Alger",
            "price": 2_000_000,
            "published_at": "2026-01-01",
        }
        for i in range(30)
    ]
    rows.append({**rows[0], "model": "Sportage"})
    nearest, level = SimilarIndex(pd.DataFrame(rows)).query("Kia", "Sportage", 2016, 60_000)
    assert level == "brand"
    assert nearest.iloc[0]["model"] == "Sportage"


def test_unknown_brand_returns_empty():
    nearest, level = SimilarIndex(generate_listings(100, seed=1)).query("Lada", "Niva", 2010, 1)
    assert nearest.empty and level == "none"


def test_save_and_load(tmp_path):
    index = SimilarIndex(generate_listings(100, seed=2))
    index.save(tmp_path / "l.parquet")
    assert len(SimilarIndex.load(tmp_path / "l.parquet").listings) == 100
