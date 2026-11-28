"""Listing-level filters: non-sale offers and reposted duplicates."""

import hashlib
import re
import unicodedata

import pandas as pd

# reason -> patterns (matched on accent-free lowercase text)
NON_SALE_RULES: dict[str, tuple[str, ...]] = {
    "rent": (r"\blocation\b", r"\ba louer\b", r"\bkra\b", r"\bkrai\b", "كراء", "للكراء"),
    "credit": (r"\bcredit\b", r"\bfacilite", r"\btaksit\b", "تقسيط", r"\bpar tranches?\b"),
    "lease": (r"\bleasing\b", r"\blld\b", r"\bloa\b"),
    "exchange": (r"\bechange\b", r"\bnbadel\b", r"\btbadel\b", "تبديل"),
    "parts": (r"\bpieces? detachees?\b", r"\bpour pieces\b", r"\bcasse\b"),
}

_COMPILED = {
    reason: [re.compile(p) for p in patterns] for reason, patterns in NON_SALE_RULES.items()
}


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in text if not unicodedata.combining(c)).lower()


def non_sale_reason(title: str, description: str = "") -> str | None:
    """Reason the listing is not a plain sale (rent, credit, ...), or None."""
    text = _plain(f"{title} {description}")
    for reason, patterns in _COMPILED.items():
        if any(p.search(text) for p in patterns):
            return reason
    return None


def hash_phone(phone) -> str | None:
    """Stable short hash of a phone number; the number itself is never kept."""
    if phone is None or (isinstance(phone, float) and pd.isna(phone)):
        return None
    digits = re.sub(r"\D", "", str(phone))
    if not digits:
        return None
    digits = digits[-9:]  # drop 0 / +213 / 00213 prefixes
    return hashlib.sha256(digits.encode()).hexdigest()[:16]


DUPLICATE_KEY = ["brand", "model", "year", "mileage", "wilaya", "price", "phone_hash"]


def drop_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Keep the latest publication of each (brand, model, year, mileage, wilaya, price, phone)."""
    key = [c for c in DUPLICATE_KEY if c in df.columns]
    ordered = df.sort_values("published_at", kind="stable") if "published_at" in df else df
    kept = ordered.drop_duplicates(subset=key, keep="last").sort_index()
    return kept, len(df) - len(kept)
