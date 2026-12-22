"""Offline estimates for model calls. Rates are USD per million tokens."""

import json
from decimal import Context, Decimal, localcontext
from typing import Annotated, Literal, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

Count = Annotated[int, Field(strict=True, ge=0, le=10**12)]


def _exact_rate(value: object) -> object:
    if type(value) not in (str, int, Decimal):
        raise ValueError("use a quoted decimal or integer for a token rate")
    return value


Rate = Annotated[
    Decimal,
    Field(ge=0, max_digits=18, decimal_places=12, allow_inf_nan=False),
    BeforeValidator(_exact_rate),
]


class TokenUsage(BaseModel):
    """Disjoint counts: cached tokens must not also appear in uncached input."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    uncached_input: Count
    output: Count
    cache_read: Count = 0
    cache_write_5m: Count = 0
    cache_write_1h: Count = 0

    @property
    def prompt_tokens(self) -> int:
        return self.uncached_input + self.cache_read + self.cache_write_5m + self.cache_write_1h


type CacheCategory = Literal["cache_read", "cache_write_5m", "cache_write_1h"]


class CallBounds(BaseModel):
    """Upper bounds for one request, not estimates of its likely usage.

    Include every cache category the request could incur. Uncached input is
    always possible, even when a cache hit is expected.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_prompt_tokens: Count
    max_output_tokens: Count
    cache_categories: frozenset[CacheCategory]

    @property
    def max_tokens(self) -> int:
        return self.max_prompt_tokens + self.max_output_tokens


class Rates(BaseModel):
    """An omitted cache rate means unsupported, not free."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    uncached_input: Rate
    output: Rate
    cache_read: Rate | None = None
    cache_write_5m: Rate | None = None
    cache_write_1h: Rate | None = None


def _tier_max(rates: Rates, prompt: int, bounds: CallBounds) -> Decimal:
    input_rate = rates.uncached_input
    if prompt:
        for category in sorted(bounds.cache_categories):
            rate: Decimal | None = getattr(rates, category)
            if rate is None:
                raise ValueError(f"missing rate for {category}")
            input_rate = max(input_rate, rate)
    with localcontext(Context(prec=40)):
        return (input_rate * prompt + rates.output * bounds.max_output_tokens) / 1_000_000


class PriceCard(BaseModel):
    """An inclusive prompt limit selects the standard rates for the entire call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    standard: Rates
    standard_prompt_limit: Count | None = None
    long_prompt: Rates | None = None

    @model_validator(mode="after")
    def _paired_tiers(self) -> Self:
        if (self.standard_prompt_limit is None) != (self.long_prompt is None):
            raise ValueError("standard_prompt_limit and long_prompt must be supplied together")
        return self

    def max_cost_usd(self, bounds: CallBounds) -> Decimal:
        """Maximum API charge across all reachable tiers at the configured prices."""
        prompt = bounds.max_prompt_tokens
        limit = self.standard_prompt_limit
        if limit is None or prompt <= limit or self.long_prompt is None:
            return _tier_max(self.standard, prompt, bounds)
        # Rates need not increase with prompt size. Check both tier endpoints.
        return max(
            _tier_max(self.standard, limit, bounds),
            _tier_max(self.long_prompt, prompt, bounds),
        )

    def cost_usd(self, usage: TokenUsage) -> Decimal:
        rates = self.standard
        limit = self.standard_prompt_limit
        if limit is not None and usage.prompt_tokens > limit and self.long_prompt is not None:
            rates = self.long_prompt

        # Enough precision for all five bounded products, independent of caller rounding.
        with localcontext(Context(prec=40)):
            total = rates.uncached_input * usage.uncached_input + rates.output * usage.output
            for category, count, rate in (
                ("cache_read", usage.cache_read, rates.cache_read),
                ("cache_write_5m", usage.cache_write_5m, rates.cache_write_5m),
                ("cache_write_1h", usage.cache_write_1h, rates.cache_write_1h),
            ):
                if not count:
                    continue
                if rate is None:
                    raise ValueError(f"missing rate for {category}")
                total += rate * count
            return total / 1_000_000


# Local refusal check only. Settlement compares reported usage with the reserved
# input ceiling. A byte-level tokenizer uses at most one token per UTF-8 byte of
# the text it sees; the provider may still add formatting and tool wrappers.
_EXPANSION = 2
_ITEM_ALLOWANCE = 64
_TOOL_ALLOWANCE = 512


def estimated_input_size(payload: object, *, items: int, tools: int) -> int:
    """Conservative local size check for one request."""
    if items < 0 or tools < 0:
        raise ValueError("item and tool counts must be non-negative")
    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode()
    return len(encoded) * _EXPANSION + items * _ITEM_ALLOWANCE + tools * _TOOL_ALLOWANCE
