"""LightGBM price model trained on log(price), with native categorical features."""

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

CATEGORICAL = ["brand", "model", "wilaya", "fuel", "gearbox"]
NUMERIC = ["car_age", "mileage"]
FEATURES = CATEGORICAL + NUMERIC

DEFAULT_PARAMS = {
    "n_estimators": 600,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 10,
    "subsample": 0.9,
    "subsample_freq": 1,
    "colsample_bytree": 0.9,
    "verbose": -1,
}


def make_features(df: pd.DataFrame, reference_year: int) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in CATEGORICAL:
        out[col] = df[col].astype(str)
    out["car_age"] = (reference_year - df["year"]).clip(lower=0)
    out["mileage"] = df["mileage"].astype(float)
    return out[FEATURES]


@dataclass
class PriceModel:
    reference_year: int
    params: dict = field(default_factory=lambda: dict(DEFAULT_PARAMS))
    categories: dict[str, list[str]] = field(default_factory=dict)
    booster: lgb.LGBMRegressor | None = None

    def _encode(self, x: pd.DataFrame) -> pd.DataFrame:
        x = x.copy()
        for col in CATEGORICAL:
            x[col] = pd.Categorical(x[col], categories=self.categories[col])
        return x

    def fit(self, df: pd.DataFrame, seed: int = 0) -> "PriceModel":
        x = make_features(df, self.reference_year)
        self.categories = {col: sorted(x[col].unique()) for col in CATEGORICAL}
        self.booster = lgb.LGBMRegressor(random_state=seed, **self.params)
        self.booster.fit(self._encode(x), np.log(df["price"]))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predicted price in DA."""
        x = self._encode(make_features(df, self.reference_year))
        return np.exp(self.booster.predict(x))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "PriceModel":
        return joblib.load(path)
