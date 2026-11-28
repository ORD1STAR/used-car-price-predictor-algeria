import numpy as np
import pandas as pd

from carprice.baselines import LinearBaseline, MedianBaseline
from carprice.synth import generate_listings


def frame(rows):
    return pd.DataFrame(rows, columns=["brand", "model", "year", "price"])


def test_median_uses_finest_group_then_falls_back():
    train = frame(
        [
            ("Kia", "Rio", 2016, 1_800_000),
            ("Kia", "Rio", 2016, 2_000_000),
            ("Kia", "Rio", 2012, 1_000_000),
            ("Kia", "Picanto", 2018, 1_500_000),
        ]
    )
    model = MedianBaseline().fit(train)
    test = frame(
        [
            ("Kia", "Rio", 2016, 0),  # exact group
            ("Kia", "Rio", 2020, 0),  # model level
            ("Kia", "Sportage", 2020, 0),  # brand level
            ("Fiat", "Tipo", 2020, 0),  # global
        ]
    )
    pred = model.predict(test)
    assert pred.tolist() == [1_900_000, 1_800_000, 1_650_000, 1_650_000]


def test_linear_baseline_is_reasonable():
    df = generate_listings(1500, seed=5)
    train, test = df.iloc[:1200], df.iloc[1200:]
    pred = LinearBaseline(2026).fit(train).predict(test)
    mape = float(np.mean(np.abs(pred - test["price"]) / test["price"]))
    assert pred.shape == (len(test),)
    assert mape < 0.25


def test_linear_handles_unseen_categories():
    df = generate_listings(300, seed=6)
    model = LinearBaseline(2026).fit(df)
    unseen = df.head(1).assign(model="Unknown", fuel="electric")
    assert model.predict(unseen)[0] > 0
