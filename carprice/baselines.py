"""Reference models: median price per (model, year) and a linear model on log price."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class MedianBaseline:
    """Median price of the same (brand, model, year), falling back to coarser groups."""

    LEVELS = (["brand", "model", "year"], ["brand", "model"], ["brand"])

    def fit(self, df: pd.DataFrame) -> "MedianBaseline":
        self.tables = [df.groupby(cols)["price"].median() for cols in self.LEVELS]
        self.global_median = float(df["price"].median())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        out = np.full(len(df), np.nan)
        for cols, table in zip(self.LEVELS, self.tables, strict=True):
            keys = pd.MultiIndex.from_frame(df[cols]) if len(cols) > 1 else df[cols[0]]
            values = table.reindex(keys).to_numpy()
            out = np.where(np.isnan(out), values, out)
        return np.where(np.isnan(out), self.global_median, out)


class LinearBaseline:
    """Ridge regression on log price: one-hot brand/model/fuel/gearbox + age + mileage."""

    CATEGORICAL = ["brand", "model", "fuel", "gearbox"]
    NUMERIC = ["car_age", "mileage"]

    def __init__(self, reference_year: int):
        self.reference_year = reference_year

    def _x(self, df: pd.DataFrame) -> pd.DataFrame:
        x = df[self.CATEGORICAL].astype(str).copy()
        x["car_age"] = (self.reference_year - df["year"]).clip(lower=0)
        x["mileage"] = df["mileage"]
        return x

    def fit(self, df: pd.DataFrame) -> "LinearBaseline":
        prep = ColumnTransformer(
            [
                ("cat", OneHotEncoder(handle_unknown="ignore"), self.CATEGORICAL),
                ("num", StandardScaler(), self.NUMERIC),
            ]
        )
        self.pipeline = make_pipeline(prep, Ridge(alpha=1.0))
        self.pipeline.fit(self._x(df), np.log(df["price"]))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.pipeline.predict(self._x(df)))
