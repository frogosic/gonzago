from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from decimal import Decimal, localcontext

import pytest
from pydantic import ValidationError

from gonzago.agents.budget import BudgetExceeded, ExperimentBudget, Held, Limits, Usage
from gonzago.agents.pricing import CallBounds, PriceCard, TokenUsage

LIMIT = Limits(tool_calls=2, turns=2, tokens=200, cost_usd=Decimal("0.0004"))
CARD = PriceCard.model_validate(
    {"standard": {"uncached_input": 1, "output": 3, "cache_read": "0.1"}}
)
FREE = PriceCard.model_validate({"standard": {"uncached_input": 0, "output": 0}})
BOUNDS = CallBounds(max_prompt_tokens=50, max_output_tokens=50, cache_categories=frozenset())
FULL = Usage(turns=1, tokens=100, cost_usd=Decimal("0.0002"))


def budget(limits: Limits = LIMIT) -> ExperimentBudget:
    ledger = ExperimentBudget(per_run=LIMIT, experiment=LIMIT)
    ledger.start_run("a", limits)
    ledger.start_run("b", limits)
    return ledger


def test_settlement_releases_only_unused_capacity_in_both_scopes() -> None:
    ledger = budget()
    first = ledger.reserve("a", BOUNDS, CARD)
    second = ledger.reserve("b", BOUNDS, CARD)
    assert ledger.usage("a") == FULL
    assert ledger.usage() == FULL + FULL
    with pytest.raises(BudgetExceeded, match="experiment limit exceeded: turns"):
        ledger.reserve("a", BOUNDS, CARD)
    assert ledger.usage("a") == FULL
    assert ledger.usage() == FULL + FULL

    actual = TokenUsage(uncached_input=20, output=3)
    charge = Usage(turns=1, tokens=23, cost_usd=Decimal("0.000029"))
    with localcontext() as context:
        context.prec = 2
        assert ledger.settle(second, actual) == charge
        assert ledger.usage("b") == charge
        assert ledger.usage() == FULL + charge
    assert ledger.settle(first, None) == FULL
    assert ledger.usage() == FULL + charge


@pytest.mark.parametrize(
    ("dimension", "value"),
    [("turns", 0), ("tokens", 99), ("cost_usd", "0.000199")],
)
def test_run_limit_rejects_before_charging(dimension: str, value: int | str) -> None:
    ledger = budget(Limits.model_validate(LIMIT.model_dump() | {dimension: value}))
    with pytest.raises(BudgetExceeded) as error:
        ledger.reserve("a", BOUNDS, CARD)
    assert (error.value.scope, error.value.dimension) == ("run", dimension)
    assert ledger.usage("a") == ledger.usage() == Usage()


@pytest.mark.parametrize(("dimension", "value"), [("tokens", 150), ("cost_usd", "0.0003")])
def test_pending_calls_count_until_reconciled(dimension: str, value: int | str) -> None:
    ledger = budget(Limits.model_validate(LIMIT.model_dump() | {dimension: value}))
    first = ledger.reserve("a", BOUNDS, CARD)
    with pytest.raises(BudgetExceeded, match=dimension):
        ledger.reserve("a", BOUNDS, CARD)
    ledger.settle(first, TokenUsage(uncached_input=10, output=0))
    ledger.reserve("a", BOUNDS, CARD)
    assert ledger.usage() == Usage(turns=2, tokens=110, cost_usd=Decimal("0.00021"))


def test_tool_limits_apply_across_runs_and_cannot_be_reset() -> None:
    ledger = budget(LIMIT.model_copy(update={"tool_calls": 1}))
    ledger.count_tool_call("a")
    with pytest.raises(ValueError, match="already started"):
        ledger.start_run("a", LIMIT)
    with pytest.raises(BudgetExceeded, match="run limit exceeded: tool_calls"):
        ledger.count_tool_call("a")
    ledger.count_tool_call("b")
    ledger.start_run("c", LIMIT)
    with pytest.raises(BudgetExceeded, match="experiment limit exceeded: tool_calls"):
        ledger.count_tool_call("c")
    assert ledger.usage("c") == Usage()
    assert ledger.usage() == Usage(tool_calls=2)


def test_zero_api_cost_does_not_disable_token_limits() -> None:
    ledger = budget(LIMIT.model_copy(update={"tokens": 100, "cost_usd": Decimal(0)}))
    ledger.reserve("a", BOUNDS, FREE)
    with pytest.raises(BudgetExceeded, match="tokens"):
        ledger.reserve("a", BOUNDS, FREE)
    assert ledger.usage() == Usage(turns=1, tokens=100)


def test_foreign_copied_and_replayed_receipts_cannot_refund_usage() -> None:
    ledger = budget()
    receipt = ledger.reserve("a", BOUNDS, CARD)
    empty = TokenUsage(uncached_input=0, output=0)
    with pytest.raises(ValueError, match="reservation"):
        budget().settle(receipt, empty)
    with pytest.raises(ValueError, match="reservation"):
        ledger.settle(replace(receipt), empty)
    ledger.settle(receipt, None)
    with pytest.raises(ValueError, match="reservation"):
        ledger.settle(receipt, empty)
    assert ledger.usage() == FULL


@pytest.mark.parametrize(
    "actual",
    [
        TokenUsage(uncached_input=51, output=0),
        TokenUsage(uncached_input=0, output=51),
        TokenUsage(uncached_input=0, cache_read=1, output=0),
        TokenUsage(uncached_input=60, output=60),
    ],
)
def test_unexpected_usage_is_counted_and_stops_every_run(actual: TokenUsage) -> None:
    ledger = budget()
    receipt = ledger.reserve("a", BOUNDS, CARD)
    with pytest.raises(RuntimeError, match="exceeded its reservation"):
        ledger.settle(receipt, actual)
    assert (
        ledger.usage()
        == ledger.usage("a")
        == Usage(
            turns=1, tokens=actual.prompt_tokens + actual.output, cost_usd=CARD.cost_usd(actual)
        )
    )
    with pytest.raises(RuntimeError, match="experiment stopped"):
        ledger.reserve("b", BOUNDS, CARD)
    with pytest.raises(RuntimeError, match="experiment stopped"):
        ledger.count_tool_call("b")


def test_missing_price_before_dispatch_or_after_response() -> None:
    ledger = budget()
    cached = BOUNDS.model_copy(update={"cache_categories": frozenset({"cache_write_1h"})})
    with pytest.raises(ValueError, match="cache_write_1h"):
        ledger.reserve("a", cached, CARD)
    assert ledger.usage() == Usage()
    receipt = ledger.reserve("a", BOUNDS, CARD)
    with pytest.raises(ValueError, match="cache_write_1h"):
        ledger.settle(receipt, TokenUsage(uncached_input=0, output=0, cache_write_1h=1))
    with pytest.raises(RuntimeError, match="experiment stopped"):
        ledger.reserve("b", BOUNDS, CARD)


def test_held_reservations_are_counted_apart_from_reported_charges() -> None:
    limits = Limits(tool_calls=2, turns=9, tokens=900, cost_usd=Decimal("0.01"))
    ledger = ExperimentBudget(per_run=limits, experiment=limits)
    ledger.start_run("a", limits)
    ledger.start_run("b", limits)
    ledger.settle(ledger.reserve("a", BOUNDS, CARD), TokenUsage(uncached_input=20, output=3))
    ledger.cancel_before_dispatch(ledger.reserve("a", BOUNDS, CARD))
    assert ledger.held("a") == Held()

    ledger.settle(ledger.reserve("a", BOUNDS, CARD), None)
    assert ledger.held("a") == Held(1, FULL.tokens, FULL.cost_usd)
    ledger.settle(ledger.reserve("a", BOUNDS, CARD), None, unreturned_ms=12.5)
    assert ledger.held("a") == Held(2, 2 * FULL.tokens, 2 * FULL.cost_usd, 12.5)
    assert ledger.usage("a").tokens == 23 + 2 * FULL.tokens
    assert ledger.held("b") == Held()

    unpriced = TokenUsage(uncached_input=0, output=0, cache_write_1h=1)
    with pytest.raises(ValueError, match="cache_write_1h"):
        ledger.settle(ledger.reserve("b", BOUNDS, CARD), unpriced)
    assert ledger.held("b") == Held(1, FULL.tokens, FULL.cost_usd)


def test_run_settings_cannot_raise_either_hard_cap() -> None:
    smaller = LIMIT.model_copy(update={"tokens": 100})
    for run, experiment in [(LIMIT, smaller), (smaller, LIMIT)]:
        ledger = ExperimentBudget(per_run=run, experiment=experiment)
        with pytest.raises(BudgetExceeded, match="tokens"):
            ledger.start_run("a", LIMIT)
        ledger.start_run("a", smaller)


def test_concurrent_runs_share_one_spending_cap() -> None:
    limits = LIMIT.model_copy(update={"turns": 10, "tokens": 1000})
    ledger = ExperimentBudget(per_run=LIMIT, experiment=limits)

    def reserve(i: int) -> bool:
        ledger.start_run(str(i), LIMIT)
        try:
            ledger.reserve(str(i), BOUNDS, CARD)
        except BudgetExceeded as error:
            assert (error.scope, error.dimension) == ("experiment", "cost_usd")
            return False
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(reserve, range(8))) == 2
    assert ledger.usage() == FULL + FULL


@pytest.mark.parametrize("bad", [{"tokens": -1}, {"cost_usd": 0.1}, {"turns": True}])
def test_invalid_caps_are_rejected(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Limits.model_validate(LIMIT.model_dump() | bad)
