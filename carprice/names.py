"""Canonical brand and model names from messy listing text."""

import re
import unicodedata

from carprice.catalog import CATALOG

ROMAN = {"ii": "2", "iii": "3", "iv": "4", "v": "5", "vi": "6", "vii": "7", "viii": "8"}

BRAND_ALIASES = {
    "vw": "Volkswagen",
    "volks": "Volkswagen",
    "wolswagen": "Volkswagen",
    "renaut": "Renault",
    "peugot": "Peugeot",
    "hyundaï": "Hyundai",
    "hundai": "Hyundai",
    "seat": "Seat",
    "toyota": "Toyota",
    "dacia": "Dacia",
    "fiat": "Fiat",
    "chery": "Chery",
    "kia": "Kia",
}

# brand -> alias (already normalized by _key) -> canonical model
MODEL_ALIASES: dict[str, dict[str, str]] = {
    "Volkswagen": {"golf 7": "Golf 7", "golf 8": "Golf 8", "polo": "Polo", "caddy": "Caddy"},
    "Renault": {
        "symbol": "Symbol",
        "clio 4": "Clio 4",
        "clio 5": "Clio 5",
        "megane": "Megane",
    },
    "Dacia": {"logan": "Logan", "sandero": "Sandero", "stepway": "Stepway", "duster": "Duster"},
    "Hyundai": {"accent": "Accent", "i10": "i10", "i 10": "i10", "tucson": "Tucson"},
    "Kia": {"picanto": "Picanto", "rio": "Rio", "sportage": "Sportage"},
    "Chery": {"tiggo 2": "Tiggo 2", "tiggo 4": "Tiggo 4"},
}


def _key(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    # split letters from digits: "golf7" -> "golf 7", "tiggo4" -> "tiggo 4"
    text = re.sub(r"(?<=[a-z])(?=\d)", " ", text)
    words = [ROMAN.get(w, w) for w in text.split()]
    return " ".join(words)


def normalize_brand(text) -> str | None:
    if text is None:
        return None
    key = _key(text)
    for brand in CATALOG:
        if key == brand.lower():
            return brand
    return BRAND_ALIASES.get(key)


def _aliases(brand: str) -> dict[str, str]:
    aliases = {_key(model): model for model in CATALOG[brand]}
    aliases.update(MODEL_ALIASES.get(brand, {}))
    return aliases


def normalize_model(brand: str | None, text) -> str | None:
    """Canonical model of `brand` found in `text` (title or model field), or None.

    The longest alias that appears as whole words wins, so "golf 7 highline"
    gives "Golf 7" and never just a prefix match on unrelated words.
    """
    if brand not in CATALOG or text is None:
        return None
    key = f" {_key(text)} "
    best = None
    for alias, model in _aliases(brand).items():
        if f" {alias} " in key and (best is None or len(alias) > len(best[0])):
            best = (alias, model)
    return best[1] if best else None


def find_brand_model(title: str) -> tuple[str | None, str | None]:
    """Brand and model from a listing title such as "VW golf7 highline 2016"."""
    words = _key(title).split()
    for i in range(len(words)):
        brand = normalize_brand(words[i])
        if brand:
            return brand, normalize_model(brand, " ".join(words[i + 1 :]))
    return None, None
