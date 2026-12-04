"""Nearest listings to a car: same brand and model first, then year, mileage and fuel."""

from pathlib import Path

import numpy as np
import pandas as pd

PUBLIC_COLUMNS = [
    "brand",
    "model",
    "year",
    "mileage",
    "fuel",
    "gearbox",
    "wilaya",
    "price",
    "published_at",
]
MIN_CANDIDATES = 20
# scale of one "unit" of difference: 1 year ~ 15 000 km ~ a different fuel
YEAR_SCALE, MILEAGE_SCALE, FUEL_PENALTY = 1.0, 15_000.0, 1.5


class SimilarIndex:
    def __init__(self, listings: pd.DataFrame):
        cols = [c for c in PUBLIC_COLUMNS if c in listings.columns]
        self.listings = listings[cols].reset_index(drop=True)

    def query(
        self, brand: str, model: str, year: int, mileage: int, fuel: str | None = None, k: int = 20
    ) -> tuple[pd.DataFrame, str]:
        """Return up to k closest listings and the level used ("model" or "brand")."""
        df = self.listings
        level = "model"
        pool = df[(df["brand"] == brand) & (df["model"] == model)]
        if len(pool) < MIN_CANDIDATES:
            level = "brand"
            pool = df[df["brand"] == brand]
        if pool.empty:
            return pool, "none"
        dist = np.sqrt(
            ((pool["year"] - year) / YEAR_SCALE) ** 2
            + ((pool["mileage"] - mileage) / MILEAGE_SCALE) ** 2
        )
        if fuel is not None and "fuel" in pool:
            dist = dist + np.where(pool["fuel"] == fuel, 0.0, FUEL_PENALTY)
        if level == "brand":
            dist = dist + np.where(pool["model"] == model, 0.0, FUEL_PENALTY)
        nearest = pool.assign(distance=dist).nsmallest(k, "distance")
        return nearest.reset_index(drop=True), level

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.listings.to_parquet(path, index=False)

    @staticmethod
    def load(path: str | Path) -> "SimilarIndex":
        return SimilarIndex(pd.read_parquet(path))
