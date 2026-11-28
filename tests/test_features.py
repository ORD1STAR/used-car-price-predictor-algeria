import pandas as pd

from carprice.features import (
    FLAGS,
    description_flags,
    engineer,
    model_group,
    rare_models,
    region_of,
)
from carprice.geo import OFFICIAL_NAMES
from carprice.model import PriceModel
from carprice.synth import generate_listings


def test_regions():
    assert region_of("Alger") == "north"
    assert region_of("Setif") == "highlands"
    assert region_of("Ouargla") == "south"
    assert {region_of(w) for w in OFFICIAL_NAMES} == {"north", "highlands", "south"}


def test_description_flags():
    flags = description_flags("Golf 7 première main, full options, papiers ok")
    assert flags == {
        "first_hand": 1,
        "imported": 0,
        "full_options": 1,
        "accident": 0,
        "papers_ok": 1,
    }
    assert description_flags("سيارة مستوردة، حادث خفيف")["imported"] == 1
    assert description_flags(None) == dict.fromkeys(FLAGS, 0)


def test_engineer_columns():
    df = pd.DataFrame(
        [
            {
                "brand": "Kia",
                "model": "Rio",
                "year": 2016,
                "mileage": 100_000,
                "wilaya": "Djelfa",
                "description": "voiture accidentée",
            }
        ]
    )
    out = engineer(df, 2026).iloc[0]
    assert out["car_age"] == 10 and out["km_per_year"] == 10_000
    assert out["region"] == "highlands" and out["accident"] == 1
    assert out["seller_type"] == "unknown"


def test_km_per_year_for_new_car():
    df = pd.DataFrame(
        [{"brand": "Kia", "model": "Rio", "year": 2026, "mileage": 5_000, "wilaya": "Alger"}]
    )
    assert engineer(df, 2026).iloc[0]["km_per_year"] == 5_000


def test_rare_models_fall_back_to_brand_other():
    df = pd.DataFrame(
        {"brand": ["Kia"] * 25 + ["Kia"] * 3, "model": ["Rio"] * 25 + ["Picanto"] * 3}
    )
    rare = rare_models(df)
    assert rare == {"Kia|Picanto"}
    assert model_group("Kia", "Picanto", rare) == "Kia other"
    assert model_group("Kia", "Rio", rare) == "Rio"
    assert model_group("Kia", "Sportage", rare, known={"Rio", "Picanto"}) == "Kia other"


def test_model_uses_engineered_features(tmp_path):
    df = generate_listings(800, seed=4)
    model = PriceModel(reference_year=2026).fit(df)
    assert "km_per_year" in model.booster.feature_name_
    unseen = df.head(1).assign(model="Unknown Model")
    assert model.predict(unseen)[0] > 0
