"""Evaluation: metrics, error breakdowns and a comparison table across models."""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from carprice.baselines import LinearBaseline, MedianBaseline
from carprice.model import PriceModel

PRICE_BUCKETS = [0, 1_000_000, 2_000_000, 4_000_000, np.inf]
BUCKET_LABELS = ["< 1M", "1M-2M", "2M-4M", "> 4M"]


def regression_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = np.abs(y_pred - y_true)
    return {
        "n": int(len(y_true)),
        "mae_da": float(err.mean()),
        "mape": float((err / y_true).mean()),
        "r2_log": float(r2_score(np.log(y_true), np.log(y_pred))),
    }


def breakdown(df: pd.DataFrame, pred: np.ndarray) -> dict:
    """MAPE and MAE by price bucket and by brand."""
    frame = df.assign(pred=pred, ape=np.abs(pred - df["price"]) / df["price"])
    frame["bucket"] = pd.cut(frame["price"], PRICE_BUCKETS, labels=BUCKET_LABELS)
    out = {}
    for col in ("bucket", "brand"):
        groups = frame.groupby(col, observed=True)
        out[col] = {
            str(name): {
                "n": int(len(g)),
                "mape": float(g["ape"].mean()),
                "mae_da": float((g["pred"] - g["price"]).abs().mean()),
            }
            for name, g in groups
        }
    return out


def random_split(df: pd.DataFrame, seed: int = 0, test_size: float = 0.2):
    return train_test_split(df, test_size=test_size, random_state=seed)


def time_split(df: pd.DataFrame, test_share: float = 0.2):
    """Train on the oldest listings, test on the newest `test_share` by publication date."""
    if "published_at" not in df.columns or df["published_at"].isna().any():
        raise ValueError("time split needs a published_at date on every listing")
    dates = pd.to_datetime(df["published_at"])
    cutoff = dates.quantile(1 - test_share)
    train, test = df[dates < cutoff], df[dates >= cutoff]
    if train.empty or test.empty:
        raise ValueError("time split produced an empty side, check the dates")
    return train, test


def model_factories(reference_year: int, params: dict | None = None) -> dict[str, Callable]:
    def lgbm():
        model = PriceModel(reference_year=reference_year)
        if params:
            model.params.update(params)
        return model

    return {
        "median_model_year": MedianBaseline,
        "linear_log": lambda: LinearBaseline(reference_year),
        "lightgbm": lgbm,
    }


def compare_models(
    train_df: pd.DataFrame, test_df: pd.DataFrame, reference_year: int, params: dict | None = None
) -> dict:
    results = {}
    for name, factory in model_factories(reference_year, params).items():
        pred = factory().fit(train_df).predict(test_df)
        results[name] = {**regression_metrics(test_df["price"], pred)}
        if name == "lightgbm":
            results[name]["breakdown"] = breakdown(test_df, pred)
    return results


def comparison_markdown(all_results: dict[str, dict]) -> str:
    lines = [
        "# Model comparison",
        "",
        "| Split | Model | MAE (DA) | MAPE | R² (log) |",
        "|-------|-------|----------|------|----------|",
    ]
    for split, results in all_results.items():
        for name, m in results.items():
            lines.append(
                f"| {split} | {name} | {m['mae_da']:,.0f} | {m['mape']:.1%} | {m['r2_log']:.3f} |"
            )
    best = all_results.get("random", {}).get("lightgbm", {}).get("breakdown")
    if best:
        lines += ["", "## LightGBM error by price bucket (random split)", ""]
        lines += ["| Bucket | n | MAPE |", "|--------|---|------|"]
        lines += [f"| {k} | {v['n']} | {v['mape']:.1%} |" for k, v in best["bucket"].items()]
    return "\n".join(lines) + "\n"


def run_evaluation(
    df: pd.DataFrame,
    reference_year: int,
    out_dir: str | Path,
    seed: int = 0,
    splits: dict[str, Callable] | None = None,
) -> dict:
    splits = splits or {
        "random": lambda d: random_split(d, seed),
        "time": lambda d: time_split(d),
    }
    all_results = {}
    for name, split in splits.items():
        train_df, test_df = split(df)
        all_results[name] = compare_models(train_df, test_df, reference_year)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    (out_dir / "comparison.md").write_text(comparison_markdown(all_results), encoding="utf-8")
    return all_results
