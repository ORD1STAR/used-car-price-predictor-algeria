import pytest

from carprice.mileage import clean_mileage

REF = 2026


@pytest.mark.parametrize(
    ("km", "year", "expected"),
    [
        (150, 2016, (150_000, "fixed_thousands")),
        (85, 2020, (85_000, "fixed_thousands")),
        (120_000, 2015, (120_000, "ok")),
        (300, 2026, (300, "ok")),  # new car with a few hundred km
        (900, 2025, (900, "ok")),  # 1-year-old car: no thousands fix
        ("95000", 2018, (95_000, "ok")),
    ],
)
def test_valid_and_fixed(km, year, expected):
    assert clean_mileage(km, year, REF) == expected


@pytest.mark.parametrize(
    ("km", "year"), [(400_000, 2024), (130_000, 2026), (1_200_000, 1990), (-5, 2015)]
)
def test_impossible_values_rejected(km, year):
    assert clean_mileage(km, year, REF) == (None, "impossible")


@pytest.mark.parametrize("km", [None, float("nan"), "", "n/a"])
def test_missing_stays_missing(km):
    assert clean_mileage(km, 2015, REF) == (None, "missing")
