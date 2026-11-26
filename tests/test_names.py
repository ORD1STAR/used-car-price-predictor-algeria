import pytest

from carprice.catalog import CATALOG
from carprice.names import find_brand_model, normalize_brand, normalize_model


@pytest.mark.parametrize(
    ("brand", "text", "expected"),
    [
        ("Volkswagen", "Golf 7", "Golf 7"),
        ("Volkswagen", "golf7", "Golf 7"),
        ("Volkswagen", "GOLF VII", "Golf 7"),
        ("Volkswagen", "Golf 7 highline", "Golf 7"),
        ("Renault", "clio IV", "Clio 4"),
        ("Renault", "Mégane 3", "Megane"),
        ("Hyundai", "i 10", "i10"),
        ("Chery", "tiggo4 pro", "Tiggo 4"),
        ("Peugeot", "308 GT line", "308"),
    ],
)
def test_normalize_model(brand, text, expected):
    assert normalize_model(brand, text) == expected


@pytest.mark.parametrize(
    ("brand", "text"),
    [("Volkswagen", "Passat"), ("Renault", "Clio 3"), ("Unknown", "Golf 7"), ("Peugeot", None)],
)
def test_unknown_model_is_none(brand, text):
    assert normalize_model(brand, text) is None


def test_brand_aliases():
    assert normalize_brand("VW") == "Volkswagen"
    assert normalize_brand("renault") == "Renault"
    assert normalize_brand("Lada") is None


def test_find_in_title():
    assert find_brand_model("VW golf7 highline 2016") == ("Volkswagen", "Golf 7")
    assert find_brand_model("Vente Dacia Logan 2015 diesel") == ("Dacia", "Logan")
    assert find_brand_model("Lada Niva 2010") == (None, None)


def test_every_catalog_model_maps_to_itself():
    for brand, models in CATALOG.items():
        for model in models:
            assert normalize_model(brand, model) == model
