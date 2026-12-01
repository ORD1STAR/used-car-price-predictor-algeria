"""Random search over LightGBM parameters with early stopping on a validation split.

The caller passes training data only; the test set never reaches this module.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from carprice.model import PriceModel
from carprice.train import REFERENCE_YEAR, mape

SEARCH_SPACE = {
    "num_leaves": [15, 31, 63, 127],
    "max_depth": [-1, 6, 8, 10],
    "learning_rate": [0.02, 0.03, 0.05, 0.08, 0.1],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    "min_child_samples": [5, 10, 20, 40],
}
MAX_ESTIMATORS = 2000


def sample_params(rng: np.random.Generator) -> dict:
    return {k: v[rng.integers(len(v))] for k, v in SEARCH_SPACE.items()}


def tune(
    train_df: pd.DataFrame,
    out_path: str | Path,
    n_iter: int = 20,
    seed: int = 0,
    reference_year: int = REFERENCE_YEAR,
) -> dict:
    fit_df, val_df = train_test_split(train_df, test_size=0.2, random_state=seed)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_iter):
        params = {**sample_params(rng), "n_estimators": MAX_ESTIMATORS}
        model = PriceModel(reference_year=reference_year)
        model.params.update(params)
        model.fit(fit_df, seed=seed, eval_df=val_df)
        score = mape(val_df["price"], model.predict(val_df))
        if best is None or score < best["val_mape"]:
            params["n_estimators"] = int(model.booster.best_iteration_ or MAX_ESTIMATORS)
            best = {"params": params, "val_mape": score}
    result = {
        **best,
        "iterations": n_iter,
        "seed": seed,
        "n_fit": len(fit_df),
        "n_val": len(val_df),
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def load_params(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))["params"]
