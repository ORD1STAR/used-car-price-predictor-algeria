import pytest

from carprice.explain import explain
from carprice.model import PriceModel
from carprice.synth import generate_listings


@pytest.fixture(scope="module")
def model_and_data():
    df = generate_listings(1200, seed=14)
    return PriceModel(reference_year=2026).fit(df), df


def test_contributions_sum_to_prediction(model_and_data):
    model, df = model_and_data
    sample = df.head(5)
    for exp, pred in zip(explain(model, sample), model.predict(sample), strict=True):
        assert exp["predicted_price"] == pytest.approx(pred, rel=1e-6)
        total = exp["base_price"] + sum(f["impact_da"] for f in exp["factors"])
        assert total == pytest.approx(pred, rel=1e-6)


def test_top_factors_sorted_and_labelled(model_and_data):
    model, df = model_and_data
    top = explain(model, df.head(1), top=3)[0]["top"]
    assert len(top) == 3
    impacts = [abs(f["impact_da"]) for f in top]
    assert impacts == sorted(impacts, reverse=True)
    assert all(f["label"] for f in top)


def test_old_car_age_pushes_price_down(model_and_data):
    model, df = model_and_data
    old = df.head(1).assign(year=2005, mileage=300_000)
    factors = {f["feature"]: f["impact_da"] for f in explain(model, old)[0]["factors"]}
    assert factors["car_age"] < 0
