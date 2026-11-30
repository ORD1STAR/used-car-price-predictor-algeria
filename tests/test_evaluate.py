import json

import numpy as np
import pandas as pd
import pytest

from carprice.cli import main
from carprice.evaluate import breakdown, regression_metrics, run_evaluation
from carprice.synth import generate_listings


def test_regression_metrics_known_values():
    m = regression_metrics([100, 200], [110, 180])
    assert m["mae_da"] == pytest.approx(15)
    assert m["mape"] == pytest.approx(0.1)
    assert m["n"] == 2


def test_breakdown_buckets_and_brands():
    df = pd.DataFrame({"price": [500_000, 1_500_000, 5_000_000], "brand": ["Kia", "Kia", "Toyota"]})
    out = breakdown(df, np.array([550_000, 1_500_000, 4_000_000]))
    assert out["bucket"]["< 1M"]["mape"] == pytest.approx(0.1)
    assert out["bucket"]["> 4M"]["mape"] == pytest.approx(0.2)
    assert out["brand"]["Kia"]["n"] == 2


def test_lightgbm_beats_median_baseline(tmp_path):
    results = run_evaluation(generate_listings(2000, seed=7), 2026, tmp_path)["random"]
    assert set(results) == {"median_model_year", "linear_log", "lightgbm"}
    assert results["lightgbm"]["mape"] < results["median_model_year"]["mape"]
    saved = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert "breakdown" in saved["random"]["lightgbm"]
    assert "| random | lightgbm |" in (tmp_path / "comparison.md").read_text(encoding="utf-8")


def test_evaluate_cli(tmp_path):
    assert main(["evaluate", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "comparison.md").exists()
