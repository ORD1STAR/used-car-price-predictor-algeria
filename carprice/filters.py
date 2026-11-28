"""Listing-level filters: drop offers that are not plain sales."""

import re
import unicodedata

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
