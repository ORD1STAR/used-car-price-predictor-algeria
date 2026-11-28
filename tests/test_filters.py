import pandas as pd
import pytest

from carprice.filters import drop_duplicates, hash_phone, non_sale_reason


@pytest.mark.parametrize(
    ("title", "reason"),
    [
        ("Location voiture Clio 4 Alger", "rent"),
        ("Clio 4 kra b nhar", "rent"),
        ("سيارة للكراء", "rent"),
        ("Symbol 2018 par facilité", "credit"),
        ("Dacia Logan crédit bancaire", "credit"),
        ("بيع بالتقسيط", "credit"),
        ("Golf 7 leasing", "lease"),
        ("Polo 2015 échange possible", "exchange"),
        ("Megane pour pièces", "parts"),
    ],
)
def test_non_sale_listings_are_flagged(title, reason):
    assert non_sale_reason(title) == reason


@pytest.mark.parametrize(
    "title", ["Renault Clio 4 2017 diesel", "Golf 7 highline full options", "بيع سيارة رونو"]
)
def test_normal_sales_pass(title):
    assert non_sale_reason(title) is None


def test_description_is_checked_too():
    assert non_sale_reason("Clio 4", "possible par crédit") == "credit"


def test_phone_hash_is_prefix_insensitive_and_opaque():
    h = hash_phone("0550 12 34 56")
    assert h == hash_phone("+213550123456") == hash_phone("00213-550-12-34-56")
    assert "550" not in h and len(h) == 16
    assert hash_phone(None) is None and hash_phone("") is None


def test_drop_duplicates_keeps_latest():
    base = {
        "brand": "Kia",
        "model": "Rio",
        "year": 2016,
        "mileage": 90000,
        "wilaya": "Oran",
        "price": 2_000_000,
        "phone_hash": "abc",
    }
    df = pd.DataFrame(
        [
            {**base, "listing_id": 1, "published_at": "2026-01-10"},
            {**base, "listing_id": 2, "published_at": "2026-03-01"},
            {**base, "listing_id": 3, "published_at": "2026-02-01", "price": 2_100_000},
        ]
    )
    kept, removed = drop_duplicates(df)
    assert removed == 1
    assert sorted(kept["listing_id"]) == [2, 3]
