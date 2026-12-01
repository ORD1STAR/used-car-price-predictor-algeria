import numpy as np
import pytest

from carprice.model import PriceModel
from carprice.synth import generate_listings
from carprice.train import train


def test_range_is_ordered_for_every_prediction():
    df = generate_listings(900, seed=12)
    model = PriceModel(reference_year=2026).fit(df.iloc[:700], with_range=True)
    low, mid, high = model.predict_range(df.iloc[700:])
    assert np.all(low <= mid) and np.all(mid <= high)
    assert np.all(high > low)


def test_range_needs_quantile_models():
    df = generate_listings(200, seed=13)
    with pytest.raises(RuntimeError):
        PriceModel(reference_year=2026).fit(df).predict_range(df)


def test_coverage_reported_and_saved_with_model(tmp_path):
    metrics = train(model_path=tmp_path / "m.joblib")
    assert 0.7 <= metrics["val_range_coverage"] <= 0.9
    loaded = PriceModel.load(tmp_path / "m.joblib")
    assert set(loaded.quantiles) == {0.1, 0.9}
