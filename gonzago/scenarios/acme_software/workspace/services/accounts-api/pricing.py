"""Seat pricing for Acme Planner subscriptions. All amounts are in cents."""

SEAT_PRICES = {
    "starter": {{ starter_price }},
    "team": {{ team_price }},
    "business": {{ business_price }},
}
ANNUAL_DISCOUNT_PERCENT = {{ annual_discount_percent }}
VOLUME_DISCOUNT_SEATS = 50
VOLUME_DISCOUNT_PERCENT = 10


def monthly_total(plan: str, seats: int) -> int:
    """Monthly price for a plan; subscriptions with 50 or more seats get the volume discount."""
    if seats < 1:
        raise ValueError("a subscription needs at least one seat")
    total = SEAT_PRICES[plan] * seats
    if seats > VOLUME_DISCOUNT_SEATS:
        total -= total * VOLUME_DISCOUNT_PERCENT // 100
    return total


def annual_total(plan: str, seats: int) -> int:
    """Yearly price for a plan, with the annual discount applied."""
    total = monthly_total(plan, seats) * 12
    return total - total * ANNUAL_DISCOUNT_PERCENT // 100
