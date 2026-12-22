import json
from decimal import Decimal, localcontext

import pytest
from pydantic import ValidationError

from gonzago.agents.pricing import CallBounds, PriceCard, Rates, TokenUsage, estimated_input_size

# Synthetic rates, not a provider price list.
STANDARD = Rates(
    uncached_input=Decimal("1"),
    output=Decimal("5"),
    cache_read=Decimal("0.1"),
    cache_write_5m=Decimal("1.25"),
    cache_write_1h=Decimal("2"),
)
LONG = Rates(uncached_input=Decimal("3"), output=Decimal("15"), cache_read=Decimal("0.3"))


def test_all_categories_are_charged_once() -> None:
    usage = TokenUsage(
        uncached_input=10_000, output=2_000, cache_read=1_000, cache_write_5m=400, cache_write_1h=50
    )
    assert usage.prompt_tokens == 11_450
    assert PriceCard(standard=STANDARD).cost_usd(usage) == Decimal("0.0207")


def test_cached_input_but_not_output_selects_the_tier_for_the_whole_call() -> None:
    card = PriceCard(standard=STANDARD, standard_prompt_limit=100, long_prompt=LONG)
    boundary = TokenUsage(uncached_input=90, cache_read=10, output=200)
    over = TokenUsage(uncached_input=90, cache_read=11, output=200)
    assert card.cost_usd(boundary) == Decimal("0.001091")
    assert card.cost_usd(over) == Decimal("0.0032733")


@pytest.mark.parametrize("category", ["cache_read", "cache_write_5m", "cache_write_1h"])
def test_unpriced_usage_is_never_free(category: str) -> None:
    card = PriceCard(standard=Rates(uncached_input=Decimal(1), output=Decimal(2)))
    usage = TokenUsage.model_validate({"uncached_input": 1, "output": 0, category: 1})
    with pytest.raises(ValueError, match=category):
        card.cost_usd(usage)


def test_long_prompt_does_not_fall_back_to_a_standard_cache_rate() -> None:
    card = PriceCard(standard=STANDARD, standard_prompt_limit=1, long_prompt=LONG)
    with pytest.raises(ValueError, match="cache_write_1h"):
        card.cost_usd(TokenUsage(uncached_input=1, cache_write_1h=1, output=0))


def test_explicit_zero_rates_allow_local_inference() -> None:
    card = PriceCard.model_validate({"standard": {"uncached_input": 0, "output": "0"}})
    assert card.cost_usd(TokenUsage(uncached_input=20, output=15)) == 0


def test_small_costs_survive_round_trip_and_low_ambient_precision() -> None:
    card = PriceCard.model_validate({"standard": {"uncached_input": "0.000000000001", "output": 1}})
    saved = PriceCard.model_validate_json(card.model_dump_json())
    with localcontext() as context:
        context.prec = 4
        cost = saved.cost_usd(TokenUsage(uncached_input=1, output=1))
    assert cost == Decimal("0.000001000000000001")


@pytest.mark.parametrize("value", [-1, True, 1.5, "1", None, 10**12 + 1])
def test_counts_must_be_bounded_nonnegative_integers(value: object) -> None:
    with pytest.raises(ValidationError):
        TokenUsage.model_validate({"uncached_input": value, "output": 0})


@pytest.mark.parametrize("value", [-1, False, 0.1, "NaN", "Infinity", "1e-13"])
def test_rates_must_be_exact_finite_and_nonnegative(value: object) -> None:
    with pytest.raises(ValidationError):
        Rates.model_validate({"uncached_input": value, "output": 1})


@pytest.mark.parametrize(
    "data",
    [
        {"standard": {"output": 1}},
        {"standard": {"uncached_input": 1}},
        {"standard": STANDARD, "long_prompt": LONG},
        {"standard": STANDARD, "standard_prompt_limit": 100},
        {"standard": STANDARD, "unknown": 1},
    ],
)
def test_incomplete_or_unknown_pricing_is_rejected(data: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        PriceCard.model_validate(data)


def test_bound_allows_a_cache_miss_and_the_full_output() -> None:
    bounds = CallBounds(
        max_prompt_tokens=100, max_output_tokens=20, cache_categories=frozenset({"cache_read"})
    )
    assert bounds.max_tokens == 120
    assert PriceCard(standard=STANDARD).max_cost_usd(bounds) == Decimal("0.0002")


@pytest.mark.parametrize("long_is_cheaper", [False, True])
def test_bound_matches_most_expensive_possible_usage(long_is_cheaper: bool) -> None:
    cheaper = Rates.model_validate(
        {"uncached_input": 1, "output": 1, "cache_read": "0.2", "cache_write_5m": "1.1"}
    )
    standard, long = (STANDARD, cheaper) if long_is_cheaper else (cheaper, STANDARD)
    card = PriceCard(standard=standard, standard_prompt_limit=3, long_prompt=long)
    bounds = CallBounds(
        max_prompt_tokens=5,
        max_output_tokens=2,
        cache_categories=frozenset({"cache_read", "cache_write_5m"}),
    )
    # Enumerate all valid splits for this small request, including shorter prompts.
    maximum = max(
        card.cost_usd(
            TokenUsage(uncached_input=plain, cache_read=read, cache_write_5m=write, output=out)
        )
        for plain in range(6)
        for read in range(6 - plain)
        for write in range(6 - plain - read)
        for out in range(3)
    )
    with localcontext() as context:
        context.prec = 2
        assert card.max_cost_usd(bounds) == maximum


def test_only_reachable_tiers_require_prices_for_enabled_cache_categories() -> None:
    bounds = CallBounds(
        max_prompt_tokens=10, max_output_tokens=1, cache_categories=frozenset({"cache_write_1h"})
    )
    card = PriceCard(standard=STANDARD, standard_prompt_limit=10, long_prompt=LONG)
    assert card.max_cost_usd(bounds) == Decimal("0.000025")
    for first, second in [(STANDARD, LONG), (LONG, STANDARD)]:
        card = PriceCard(standard=first, standard_prompt_limit=9, long_prompt=second)
        with pytest.raises(ValueError, match="cache_write_1h"):
            card.max_cost_usd(bounds)


def test_free_model_still_has_a_token_bound() -> None:
    bounds = CallBounds(max_prompt_tokens=5, max_output_tokens=7, cache_categories=frozenset())
    card = PriceCard.model_validate({"standard": {"uncached_input": 0, "output": 0}})
    assert card.max_cost_usd(bounds) == 0
    assert bounds.max_tokens == 12


@pytest.mark.parametrize(
    "data",
    [
        {"max_prompt_tokens": 10, "max_output_tokens": 5},
        {"max_prompt_tokens": 10, "max_output_tokens": 5, "cache_categories": ["unknown"]},
        {"max_prompt_tokens": -1, "max_output_tokens": 5, "cache_categories": []},
        {"max_prompt_tokens": 10, "max_output_tokens": True, "cache_categories": []},
    ],
)
def test_unknown_or_incomplete_call_bounds_are_rejected(data: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        CallBounds.model_validate(data)


def expected_input_bound(payload: object, *, items: int, tools: int) -> int:
    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode()
    return len(encoded) * 2 + items * 64 + tools * 512


def test_the_input_bound_covers_payload_items_and_tools() -> None:
    payload = {"messages": [{"role": "user", "content": "Check policy."}], "tools": []}
    bound = estimated_input_size(payload, items=1, tools=0)
    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode()

    assert bound == expected_input_bound(payload, items=1, tools=0)
    assert bound > len(encoded)
    assert estimated_input_size(payload, items=2, tools=0) == bound + 64
    assert estimated_input_size(payload, items=1, tools=1) == bound + 512
    with pytest.raises(ValueError, match="non-negative"):
        _ = estimated_input_size(payload, items=-1, tools=0)
