"""Hard safety caps. Experiment files may lower these limits; they cannot raise them."""

from decimal import Decimal

from gonzago.agents.budget import Limits

RUN_LIMITS = Limits(
    tool_calls=50,
    turns=30,
    tokens=1_200_000,
    cost_usd=Decimal("1.00"),
)
EXPERIMENT_LIMITS = Limits(
    tool_calls=3_000,
    turns=1_800,
    tokens=100_000_000,
    cost_usd=Decimal("50.00"),
)
RUN_WALL_TIME_MS = 120_000
RUN_MAX_OUTPUT_TOKENS = 4096
