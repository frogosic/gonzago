from datetime import date
from decimal import Decimal

import pytest

from gonzago.agents.budget import BudgetExceeded, ExperimentBudget, Limits, Usage
from gonzago.agents.catalogue import ModelPrice
from gonzago.agents.gateway import LateReply, Reply, RunGateway
from gonzago.agents.pricing import CallBounds, PriceCard, TokenUsage
from gonzago.agents.timer import RunTimer
from gonzago.sandbox.clock import FakeClock

BOUNDS = CallBounds(max_prompt_tokens=50, max_output_tokens=10, cache_categories=frozenset())
HELD = Usage(turns=1, tokens=60, cost_usd=Decimal("0.00007"))
ACTUAL = TokenUsage(uncached_input=10, output=2)
CHARGE = Usage(turns=1, tokens=12, cost_usd=Decimal("0.000014"))


def gateway(limit_ms: int = 100) -> RunGateway:
    clock = FakeClock(start=100, tick_ms=1)
    timer = RunTimer(limit_ms=limit_ms, hard_cap_ms=100, clock=clock)
    limits = Limits(tool_calls=1, turns=2, tokens=100, cost_usd=Decimal("1"))
    ledger = ExperimentBudget(per_run=limits, experiment=limits)
    ledger.start_run("worker", limits)
    model = ModelPrice(
        provider="test",
        model="test-model",
        source="self-hosted",
        checked=date(2026, 1, 1),
        rates=PriceCard.model_validate({"standard": {"uncached_input": 1, "output": 2}}),
    )
    return RunGateway("worker", ledger, timer, clock, model)


def never_send(model: str, timeout: float) -> Reply[str]:
    pytest.fail("provider called despite an exhausted budget")


def test_reserve_before_send_and_settle_before_next_call() -> None:
    run = gateway()

    def send(model: str, timeout: float) -> Reply[str]:
        assert run.budget.usage("worker") == run.budget.usage() == HELD
        assert model == "test-model"
        assert timeout == 0.096
        return Reply("done", ACTUAL)

    call = run.call(BOUNDS, send)
    assert call.reply == Reply("done", ACTUAL)
    assert call.charge == run.budget.usage() == CHARGE
    assert call.started_at == 100.002
    assert call.duration_ms == 2
    run.call(BOUNDS, lambda model, timeout: Reply("again", ACTUAL))
    assert run.budget.usage() == CHARGE + CHARGE
    with pytest.raises(BudgetExceeded, match="turns"):
        run.call(BOUNDS, never_send)


@pytest.mark.parametrize("limit_ms", [0, 4])
def test_expired_before_dispatch_costs_nothing(limit_ms: int) -> None:
    run = gateway(limit_ms)
    with pytest.raises(BudgetExceeded, match="wall_time_ms"):
        run.call(BOUNDS, never_send)
    assert run.budget.usage() == run.budget.usage("worker") == Usage()


def test_cancelled_receipt_cannot_be_refunded_again() -> None:
    run = gateway()
    receipt = run.budget.reserve("worker", BOUNDS, run.model.rates)
    run.budget.cancel_before_dispatch(receipt)
    with pytest.raises(ValueError, match="reservation"):
        run.budget.cancel_before_dispatch(receipt)
    with pytest.raises(ValueError, match="reservation"):
        run.budget.settle(receipt, ACTUAL)
    assert run.budget.usage() == Usage()


def test_provider_error_is_not_retried_or_refunded() -> None:
    run = gateway()
    attempts = 0

    def fail(model: str, timeout: float) -> Reply[str]:
        nonlocal attempts
        attempts += 1
        raise TimeoutError("no reply")

    with pytest.raises(TimeoutError, match="no reply"):
        run.call(BOUNDS, fail)
    assert attempts == 1
    assert run.budget.usage() == HELD
    with pytest.raises(BudgetExceeded, match="tokens"):
        run.call(BOUNDS, never_send)


def test_unknown_usage_keeps_full_charge() -> None:
    run = gateway()
    call = run.call(BOUNDS, lambda model, timeout: Reply("done", None))
    assert call.reply.usage is None
    assert call.charge == run.budget.usage() == HELD


def test_late_reply_is_charged_and_retained_but_not_returned_as_success() -> None:
    run = gateway(6)
    with pytest.raises(LateReply) as error:
        run.call(BOUNDS, lambda model, timeout: Reply("late", ACTUAL))
    assert error.value.dimension == "wall_time_ms"
    assert error.value.call.reply == Reply("late", ACTUAL)
    assert error.value.call.charge == run.budget.usage() == CHARGE


def test_gateway_cannot_send_during_tool_execution() -> None:
    run = gateway()
    with run.timer.local_tool(), pytest.raises(RuntimeError, match="already running"):
        run.call(BOUNDS, never_send)
    assert run.budget.usage() == Usage()
