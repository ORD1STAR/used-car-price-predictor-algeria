import pytest

from carprice.geo import OFFICIAL_NAMES, WILAYAS, normalize_wilaya
from carprice.synth import WILAYA_EFFECT


def test_58_wilayas_with_codes():
    assert sorted(WILAYAS) == list(range(1, 59))
    assert len(set(OFFICIAL_NAMES)) == 58


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Alger", "Alger"),
        ("ALGER", "Alger"),
        ("wilaya de Sétif", "Setif"),
        ("Béjaïa", "Bejaia"),
        ("tizi-ouzou", "Tizi Ouzou"),
        ("Sidi-Bel-Abbès", "Sidi Bel Abbes"),
        ("M'sila", "M'Sila"),
        ("msila", "M'Sila"),
        ("وهران", "Oran"),
        ("ولاية الجزائر", "Alger"),
        ("أم البواقي", "Oum El Bouaghi"),
        ("16", "Alger"),
        ("31 - Oran", "Oran"),
        ("bba", "Bordj Bou Arreridj"),
    ],
)
def test_normalize(raw, expected):
    assert normalize_wilaya(raw) == expected


@pytest.mark.parametrize("raw", ["Paris", "", None, "99", "0"])
def test_unknown_returns_none(raw):
    assert normalize_wilaya(raw) is None


def test_every_official_and_arabic_name_round_trips():
    for name, arabic in WILAYAS.values():
        assert normalize_wilaya(name) == name
        assert normalize_wilaya(arabic) == name


def test_synthetic_wilayas_are_official():
    assert all(normalize_wilaya(w) == w for w in WILAYA_EFFECT)
