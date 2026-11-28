import pytest

from carprice.filters import non_sale_reason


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
