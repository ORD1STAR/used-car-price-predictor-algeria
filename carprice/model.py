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
QUANTILES = (0.1, 0.9)
# simpler trees than the main model: quantile boosting overfits easily
QUANTILE_PARAMS = {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 7,
                   "min_child_samples": 60, "verbose": -1}  # fmt: skip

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
    # 10% / 90% quantile models for the price range; fitted when with_range=True
    quantiles: dict[float, lgb.LGBMRegressor] = field(default_factory=dict)
    range_margin: float = 0.0

    def features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Model input matrix with categorical dtypes fixed at training time."""
        known = self.known_models or None
        x = engineer(df, self.reference_year, self.rare, known)[FEATURES].copy()
        for col in CATEGORICAL:
            x[col] = pd.Categorical(x[col].astype(str), categories=self.categories[col])
        return x

    def fit(
        self,
        df: pd.DataFrame,
        seed: int = 0,
        eval_df: pd.DataFrame | None = None,
        with_range: bool = False,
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
        x_train, y_train = self.features(df), np.log(df["price"])
        self.booster.fit(x_train, y_train, **fit_kwargs)
        self.quantiles, self.range_margin = {}, 0.0
        if with_range:
            self._fit_range(x_train, y_train.to_numpy(), seed)
        return self

    def _fit_range(self, x: pd.DataFrame, y: np.ndarray, seed: int) -> None:
        """Conformalized quantile regression on log price.

        Quantile models are fitted on 80% of the rows; the held-out 20% gives the
        margin that widens the band until it covers the target share of prices.
        Quantiles survive the log transform, so working on log price is fine.
        """
        rng = np.random.default_rng(seed)
        calib = rng.random(len(y)) < 0.2
        for alpha in QUANTILES:
            q = lgb.LGBMRegressor(
                objective="quantile", alpha=alpha, random_state=seed, **QUANTILE_PARAMS
            )
            self.quantiles[alpha] = q.fit(x[~calib], y[~calib])
        low = self.quantiles[QUANTILES[0]].predict(x[calib])
        high = self.quantiles[QUANTILES[1]].predict(x[calib])
        scores = np.maximum(low - y[calib], y[calib] - high)
        level = min(1.0, (QUANTILES[1] - QUANTILES[0]) * (1 + 1 / calib.sum()))
        self.range_margin = float(np.quantile(scores, level))

    def predict_range(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(low, median, high) prices in DA, always ordered low <= median <= high."""
        if not self.quantiles:
            raise RuntimeError("model was trained without the price range")
        x = self.features(df)
        mid = self.booster.predict(x)
        low = np.minimum(self.quantiles[QUANTILES[0]].predict(x) - self.range_margin, mid)
        high = np.maximum(self.quantiles[QUANTILES[1]].predict(x) + self.range_margin, mid)
        return np.exp(low), np.exp(mid), np.exp(high)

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
