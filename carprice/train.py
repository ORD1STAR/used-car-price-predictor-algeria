"""Training entry point: data -> model file + validation metrics."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from carprice.model import PriceModel
from carprice.similar import SimilarIndex
from carprice.synth import generate_listings

REFERENCE_YEAR = 2026
DEFAULT_MODEL = Path("models") / "price_model.joblib"


def listings_path_for(model_path: str | Path) -> Path:
    """Similar-cars index stored next to the model file."""
    model_path = Path(model_path)
    return model_path.with_name(model_path.stem + "_listings.parquet")


def load_listings(path: str | Path | None = None) -> pd.DataFrame:
    """Read clean listings, or synthetic ones when no file is given."""
    if path is None:
        return generate_listings(reference_year=REFERENCE_YEAR)
    path = Path(path)
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def mape(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_pred - y_true) / y_true))


def train(
    data_path: str | Path | None = None,
    model_path: str | Path = DEFAULT_MODEL,
    seed: int = 0,
    params: dict | None = None,
) -> dict:
    df = load_listings(data_path)
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=seed)
    model = PriceModel(reference_year=REFERENCE_YEAR)
    model.params.update(params or {})
    model.fit(train_df, seed=seed, with_range=True)
    low, pred, high = model.predict_range(val_df)
    model.save(model_path)
    SimilarIndex(df).save(listings_path_for(model_path))
    price = val_df["price"].to_numpy()
    return {
        "n_train": len(train_df),
        "n_val": len(val_df),
        "val_mae_da": float(np.mean(np.abs(pred - price))),
        "val_mape": mape(price, pred),
        # share of validation prices inside the 10-90% range (target: about 0.8)
        "val_range_coverage": float(np.mean((price >= low) & (price <= high))),
    }
