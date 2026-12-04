"""Per-prediction explanations from LightGBM TreeSHAP contributions.

LightGBM's `pred_contrib=True` returns exact TreeSHAP values on log price.
They add up to the log prediction; to show them in dinars we split the gap
between the base price and the prediction in proportion to each log
contribution, so the DA amounts also add up exactly.
"""

import numpy as np
import pandas as pd

from carprice.model import FEATURES, PriceModel

LABELS = {
    "brand": "Marque",
    "model_group": "Modèle",
    "wilaya": "Wilaya",
    "region": "Région",
    "fuel": "Carburant",
    "gearbox": "Boîte",
    "seller_type": "Vendeur",
    "car_age": "Âge",
    "mileage": "Kilométrage",
    "km_per_year": "Km par an",
    "first_hand": "Première main",
    "imported": "Importée",
    "full_options": "Full options",
    "accident": "Accident",
    "papers_ok": "Papiers OK",
}


def explain(model: PriceModel, df: pd.DataFrame, top: int = 5) -> list[dict]:
    """Explanation for each row: base price, prediction and top factors in DA."""
    contrib = model.booster.predict(model.features(df), pred_contrib=True)
    out = []
    for row in np.atleast_2d(contrib):
        log_parts, log_base = row[:-1], row[-1]
        base, pred = float(np.exp(log_base)), float(np.exp(log_base + log_parts.sum()))
        total_log = log_parts.sum()
        share = log_parts / total_log if abs(total_log) > 1e-12 else np.zeros_like(log_parts)
        da = share * (pred - base)
        factors = [
            {"feature": f, "label": LABELS.get(f, f), "impact_da": float(v)}
            for f, v in zip(FEATURES, da, strict=True)
        ]
        factors.sort(key=lambda item: abs(item["impact_da"]), reverse=True)
        out.append(
            {"base_price": base, "predicted_price": pred, "factors": factors, "top": factors[:top]}
        )
    return out
