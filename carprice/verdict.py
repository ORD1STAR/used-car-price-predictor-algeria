"""Turn a listing price and the model estimate into a verdict.

gap = (listing - predicted) / predicted
    gap > +15%  and above the range  -> overpriced
    gap < -15%  and below the range  -> good deal
    gap < -40%  and below the range  -> suspiciously cheap
    otherwise                        -> fair price

A price inside the 10-90% range is always "fair": the model is not confident
enough to call it over- or under-priced.
"""

from dataclasses import asdict, dataclass

OVER = 0.15
UNDER = -0.15
SUSPICIOUS = -0.40

MESSAGES = {
    "overpriced": "Prix trop élevé de {pct}%",
    "fair": "Prix correct",
    "good_deal": "Bonne affaire ({pct}% sous le marché)",
    "suspicious": "Prix suspect ({pct}% sous le marché), vérifiez bien",
}


@dataclass
class Verdict:
    label: str
    gap: float
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def verdict(price: float, predicted: float, low: float, high: float) -> Verdict:
    gap = (price - predicted) / predicted
    if gap > OVER and price > high:
        label = "overpriced"
    elif gap < SUSPICIOUS and price < low:
        label = "suspicious"
    elif gap < UNDER and price < low:
        label = "good_deal"
    else:
        label = "fair"
    pct = round(abs(gap) * 100)
    return Verdict(label=label, gap=round(gap, 4), message=MESSAGES[label].format(pct=pct))
