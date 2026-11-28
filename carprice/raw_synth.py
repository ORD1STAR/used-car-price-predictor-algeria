"""Messy raw listings derived from synthetic ones, to exercise the cleaning pipeline.

Adds the problems seen on real listing sites: prices written in millions or
as text, fake prices, wilaya spelling variants, model aliases in titles,
mileage written in thousands, rental and credit offers, and reposts.
"""

import json
from pathlib import Path

import numpy as np

from carprice.filters import hash_phone
from carprice.geo import WILAYAS
from carprice.synth import generate_listings

_ARABIC = {name: arabic for name, arabic in WILAYAS.values()}
MODEL_VARIANTS = {"Golf 7": "golf7", "Clio 4": "clio IV", "Tiggo 4": "tiggo4", "i10": "i 10"}


def _price_text(price: int, rng) -> str:
    style = rng.integers(4)
    if style == 0:
        return f"{price // 10_000} millions"
    if style == 1:
        return f"{price:,} DA".replace(",", " ")
    if style == 2:
        return str(price // 10_000)
    return f"{price / 1_000_000:.2f} M".replace(".", ",")


def _wilaya_text(wilaya: str, rng) -> str:
    style = rng.integers(4)
    if style == 0:
        return wilaya.upper()
    if style == 1:
        return f"wilaya de {wilaya}"
    if style == 2:
        return _ARABIC[wilaya]
    return wilaya


def generate_raw_listings(n: int = 3000, seed: int = 0, reference_year: int = 2026) -> list[dict]:
    rng = np.random.default_rng(seed + 1)
    clean = generate_listings(n, seed=seed, reference_year=reference_year)
    records = []
    for row in clean.to_dict("records"):
        model_text = (
            MODEL_VARIANTS.get(row["model"], row["model"]) if rng.random() < 0.3 else row["model"]
        )
        mileage = row["mileage"]
        if mileage > 20_000 and rng.random() < 0.05:
            mileage = mileage // 1_000  # written in thousands
        records.append(
            {
                "listing_id": int(row["listing_id"]),
                "title": f"{row['brand']} {model_text} {row['year']}",
                "brand": row["brand"],
                "model": model_text,
                "year": int(row["year"]),
                "mileage": int(mileage),
                "fuel": row["fuel"].capitalize(),
                "gearbox": row["gearbox"],
                "wilaya": _wilaya_text(row["wilaya"], rng),
                "price_raw": _price_text(int(row["price"]), rng),
                "published_at": row["published_at"],
                "description": "",
                "seller_type": "private" if rng.random() < 0.7 else "pro",
                "phone_hash": hash_phone(f"05{rng.integers(10**8):08d}"),
            }
        )
    # injected problems
    for rec in rng.choice(records, size=max(1, n // 50), replace=False):
        rec["price_raw"] = str(rng.choice(["1", "12345", "négociable", "0"]))
    for rec in rng.choice(records, size=max(1, n // 60), replace=False):
        rec["title"] = "Location " + rec["title"]
    reposts = [dict(rec, listing_id=rec["listing_id"] + 900_000) for rec in records[: n // 40]]
    return records + reposts


def write_raw(path: str | Path, records: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
