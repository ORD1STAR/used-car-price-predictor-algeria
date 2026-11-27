"""Mileage repair and plausibility rules based on the car age."""

import math

MAX_KM_PER_YEAR = 60_000
MAX_MILEAGE = 1_000_000


def clean_mileage(mileage, year: int, reference_year: int) -> tuple[int | None, str]:
    """Return (mileage in km or None, status).

    Status is one of: ok, missing, fixed_thousands, impossible.
    - Values under 1 000 on cars 2+ years old were written in thousands ("150").
    - A car cannot exceed 60 000 km per year of age (min. one year) or 1 000 000 km.
    """
    if mileage is None or (isinstance(mileage, float) and math.isnan(mileage)):
        return None, "missing"
    try:
        km = int(float(mileage))
    except (TypeError, ValueError):
        return None, "missing"
    if km < 0:
        return None, "impossible"

    age = max(reference_year - int(year), 0)
    status = "ok"
    if 0 < km < 1_000 and age >= 2:
        km *= 1_000
        status = "fixed_thousands"

    limit = min(MAX_KM_PER_YEAR * max(age, 1), MAX_MILEAGE)
    if km > limit:
        return None, "impossible"
    return km, status
