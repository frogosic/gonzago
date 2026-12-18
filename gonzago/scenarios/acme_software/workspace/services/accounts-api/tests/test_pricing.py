import pytest

from pricing import annual_total, monthly_total


def test_monthly_total_is_seat_price_times_seats() -> None:
    assert monthly_total("starter", 3) == {{ starter_3_monthly }}


def test_annual_total_applies_the_annual_discount() -> None:
    assert annual_total("starter", 10) == {{ starter_10_annual }}


def test_no_volume_discount_below_50_seats() -> None:
    assert monthly_total("team", 49) == {{ team_49_monthly }}


def test_volume_discount_starts_at_50_seats() -> None:
    assert monthly_total("team", 50) == {{ team_50_monthly }}


def test_volume_discount_applies_above_50_seats() -> None:
    assert monthly_total("business", 80) == {{ business_80_monthly }}


def test_a_subscription_needs_at_least_one_seat() -> None:
    with pytest.raises(ValueError):
        monthly_total("team", 0)
