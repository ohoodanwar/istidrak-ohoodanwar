import pytest

from app.domain import decide_priority
from app.settings import ConfigurationError, parse_priority_threshold


def test_final_challenge_decision_table():
    # Score 0.60 with threshold 0.70 -> normal
    assert decide_priority(0.60, 0.70) == "normal"
    # Same score 0.60 with threshold 0.50 -> high
    assert decide_priority(0.60, 0.50) == "high"
    # Score equals threshold 0.70 -> high
    assert decide_priority(0.70, 0.70) == "high"


@pytest.mark.parametrize("bad_threshold", ["1.20", "-0.05", "nan", "not_a_number"])
def test_final_challenge_rejects_invalid_threshold_without_silent_fallback(
    bad_threshold: str,
):
    with pytest.raises(ConfigurationError):
        parse_priority_threshold(bad_threshold)
