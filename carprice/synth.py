"""Synthetic listings that mimic the Algerian used-car market.

Used to develop and test the pipeline before real scraped data exists. Prices
follow a simple market model: new price, yearly depreciation, mileage penalty,
regional effect, gearbox/fuel premiums and log-normal noise.
"""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from carprice.catalog import CATALOG, FUELS, GEARBOXES

# a few large wilayas with a small price effect (coastal north is pricier)
WILAYA_EFFECT = {
    "Alger": 1.04,
    "Oran": 1.03,
    "Blida": 1.02,
    "Tizi Ouzou": 1.01,
    "Setif": 1.00,
    "Constantine": 1.00,
    "Bejaia": 1.01,
    "Annaba": 1.00,
    "Batna": 0.98,
    "Tlemcen": 0.99,
    "Djelfa": 0.97,
    "Ouargla": 0.96,
}


def generate_listings(n: int = 3000, seed: int = 0, reference_year: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    brand_names = list(CATALOG)
    wilayas = list(WILAYA_EFFECT)
    start = date(reference_year - 1, 1, 1)
    rows = []
    for i in range(n):
        brand = brand_names[rng.integers(len(brand_names))]
        model = list(CATALOG[brand])[rng.integers(len(CATALOG[brand]))]
        age = int(min(rng.gamma(2.2, 3.0), 25))
        year = reference_year - age
        mileage = int(max(0, rng.normal(15_000 * max(age, 0.3), 6_000 + 2_000 * age)))
        fuel = FUELS[rng.choice(3, p=[0.55, 0.35, 0.10])]
        gearbox = GEARBOXES[rng.choice(2, p=[0.8, 0.2])]
        wilaya = wilayas[rng.integers(len(wilayas))]

        price = CATALOG[brand][model]
        price *= 0.93**age
        price *= np.exp(-mileage / 600_000)
        price *= WILAYA_EFFECT[wilaya]
        price *= 1.08 if gearbox == "automatique" else 1.0
        price *= {"essence": 1.0, "diesel": 1.06, "gpl": 0.95}[fuel]
        price *= rng.lognormal(0, 0.08)
        price = int(round(price / 10_000) * 10_000)

        rows.append(
            {
                "listing_id": 100_000 + i,
                "title": f"{brand} {model} {year}",
                "brand": brand,
                "model": model,
                "year": year,
                "mileage": mileage,
                "fuel": fuel,
                "gearbox": gearbox,
                "wilaya": wilaya,
                "price": price,
                "published_at": (start + timedelta(days=int(rng.integers(0, 365)))).isoformat(),
            }
        )
    return pd.DataFrame(rows)
