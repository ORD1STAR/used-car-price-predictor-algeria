"""Parse raw listing prices into Algerian dinars.

Unit rules (Algerian usage counts in centimes: 1 "million" = 10 000 DA):
- "milliard" / "مليار": 1 milliard = 10 000 000 DA
- "million(s)" / "M" / "مليون": value >= 10 -> millions of centimes (x 10 000),
  value < 10 -> millions of dinars (x 1 000 000), e.g. "2.45 M",
  unless "centimes" is written explicitly
- bare number < 10 000 -> millions of centimes ("245" -> 2 450 000 DA)
- bare number >= 100 000 000 -> centimes (/ 100)
- bare number in between -> dinars

Results outside 100 000 - 100 000 000 DA, and placeholder prices such as
12345 or 1111111, are treated as missing.
"""

import re

MIN_PRICE = 100_000
MAX_PRICE = 100_000_000

_NUMBER_RE = re.compile(r"\d[\d\s.,]*")
_MILLIARD_RE = re.compile(r"milliard|mlyar|مليار", re.IGNORECASE)
_MILLION_RE = re.compile(r"million|mlyon|melyoun|مليون|\d\s*m\b", re.IGNORECASE)
_CENTIMES_RE = re.compile(r"centime|سنتيم", re.IGNORECASE)
_THOUSANDS_RE = re.compile(r"^\d{1,3}([ .,]\d{3})+$")


def _parse_number(raw: str) -> float | None:
    token = raw.strip().rstrip(".,").replace(" ", " ")
    if _THOUSANDS_RE.match(token):
        return float(re.sub(r"[ .,]", "", token))
    token = token.replace(" ", "")
    if token.count(",") == 1 and "." not in token:
        token = token.replace(",", ".")
    try:
        return float(token)
    except ValueError:
        return None


def _is_placeholder(value: int) -> bool:
    """Typed-in filler like 12345, 123456 or 1111111 (5 digits or more)."""
    digits = str(value)
    if len(digits) < 5:
        return False
    return len(set(digits)) == 1 or digits in "1234567890" or digits in "9876543210"


def parse_price(text) -> int | None:
    """Price in DA, or None when missing, fake or not a number."""
    if text is None:
        return None
    if isinstance(text, int | float):
        text = str(int(text))
    match = _NUMBER_RE.search(str(text))
    if not match:
        return None
    raw_number = match.group(0)
    value = _parse_number(raw_number)
    if value is None or value <= 0:
        return None
    if _is_placeholder(int(re.sub(r"\D", "", raw_number) or 0)):
        return None

    if _MILLIARD_RE.search(text):
        price = value * 10_000_000
    elif _MILLION_RE.search(text):
        centimes = value >= 10 or _CENTIMES_RE.search(text)
        price = value * (10_000 if centimes else 1_000_000)
    elif value < 10_000:
        price = value * 10_000
    elif value >= MAX_PRICE:
        price = value / 100
    else:
        price = value

    price = int(round(price))
    return price if MIN_PRICE <= price <= MAX_PRICE else None
