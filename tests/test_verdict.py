import pytest

from carprice.verdict import verdict

PRED, LOW, HIGH = 2_000_000, 1_800_000, 2_200_000


@pytest.mark.parametrize(
    ("price", "label"),
    [
        (2_500_000, "overpriced"),  # +25%, above range
        (2_100_000, "fair"),  # +5%
        (1_600_000, "good_deal"),  # -20%, below range
        (1_000_000, "suspicious"),  # -50%
        (2_300_001, "overpriced"),  # just above +15%
        (1_699_999, "good_deal"),  # just below -15%
    ],
)
def test_thresholds(price, label):
    assert verdict(price, PRED, LOW, HIGH).label == label


def test_inside_range_is_never_overpriced():
    # +20% gap but the range is wide enough to contain the price
    v = verdict(2_400_000, PRED, 1_500_000, 2_600_000)
    assert v.label == "fair"
    assert v.gap == pytest.approx(0.2)


def test_messages_show_percent():
    assert verdict(2_500_000, PRED, LOW, HIGH).message == "Prix trop élevé de 25%"
    assert "50% sous le marché" in verdict(1_000_000, PRED, LOW, HIGH).message
