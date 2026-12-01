"""LightGBM price model trained on log(price), with native categorical features."""

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from carprice.features import FLAGS, engineer, rare_models

CATEGORICAL = ["brand", "model_group", "wilaya", "region", "fuel", "gearbox", "seller_type"]
NUMERIC = ["car_age", "mileage", "km_per_year", *FLAGS]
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


@dataclass
class PriceModel:
    reference_year: int
    params: dict = field(default_factory=lambda: dict(DEFAULT_PARAMS))
    categories: dict[str, list[str]] = field(default_factory=dict)
    rare: set[str] = field(default_factory=set)
    known_models: set[str] = field(default_factory=set)
    booster: lgb.LGBMRegressor | None = None

    def features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Model input matrix with categorical dtypes fixed at training time."""
        known = self.known_models or None
        x = engineer(df, self.reference_year, self.rare, known)[FEATURES].copy()
        for col in CATEGORICAL:
            x[col] = pd.Categorical(x[col].astype(str), categories=self.categories[col])
        return x

    def fit(
        self, df: pd.DataFrame, seed: int = 0, eval_df: pd.DataFrame | None = None
    ) -> "PriceModel":
        """Fit on `df`; with `eval_df`, stop early when validation error stops improving."""
        self.rare = rare_models(df)
        self.known_models = set(df["model"])
        x = engineer(df, self.reference_year, self.rare)
        self.categories = {col: sorted(x[col].astype(str).unique()) for col in CATEGORICAL}
        self.booster = lgb.LGBMRegressor(random_state=seed, **self.params)
        fit_kwargs = {}
        if eval_df is not None:
            fit_kwargs = {
                "eval_set": [(self.features(eval_df), np.log(eval_df["price"]))],
                "callbacks": [lgb.early_stopping(50, verbose=False)],
            }
        self.booster.fit(self.features(df), np.log(df["price"]), **fit_kwargs)
        return self

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(self.features(df))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predicted price in DA."""
        return np.exp(self.predict_log(df))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "PriceModel":
        return joblib.load(path)
