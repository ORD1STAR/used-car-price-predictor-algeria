import pytest

from carprice.price import parse_price


@pytest.mark.parametrize(
    "raw",
    [
        "245 millions",
        "245 Millions",
        "2.45 M",
        "2,45 M",
        "245",
        "2 450 000 DA",
        "2.450.000",
        2450000,
        "245 مليون",
        "Prix: 245 million négociable",
    ],
)
def test_same_price_written_many_ways(raw):
    assert parse_price(raw) == 2_450_000


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1 milliard", 10_000_000),
        ("1,2 milliard", 12_000_000),
        ("98 millions", 980_000),
        ("9 M", 9_000_000),  # < 10 with million unit -> millions of dinars
        ("10 millions", 100_000),  # >= 10 -> millions of centimes
        ("9999", 99_990_000),  # largest bare number read as millions of centimes
        ("850000", 850_000),
        ("245000000", 2_450_000),  # centimes
    ],
)
def test_unit_rule_edges(raw, expected):
    assert parse_price(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "",
        "0",
        "1",
        "12345",
        "123456",
        "1111111",
        "négociable",
        "appelez",
        "prix en privé",
        "50000",
        "3 millions de centimes",
    ],
)
def test_fake_or_missing_prices(raw):
    assert parse_price(raw) is None
