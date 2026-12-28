from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from gonzago.agents.budget import (
    BudgetExceeded,
    ExperimentBudget,
    Held,
    Limits,
    ReservationExceeded,
    Usage,
)
from gonzago.agents.catalogue import ModelPrice
from gonzago.agents.gateway import LateReply, Reply, RunGateway, UndispatchedRequest
from gonzago.agents.pricing import CallBounds, PriceCard, TokenUsage
from gonzago.agents.timer import RunTimer
from gonzago.agents.transport import Deadline
from gonzago.events.chain import ChainError, event_hash
from gonzago.events.index import EventIndex
from gonzago.events.schema import ModelContent, ModelTurn, RequestedTool
from gonzago.events.store import RunLog
from gonzago.sandbox.clock import FakeClock

BOUNDS = CallBounds(max_prompt_tokens=50, max_output_tokens=10, cache_categories=frozenset())
HELD = Usage(turns=1, tokens=60, cost_usd=Decimal("0.00007"))
ACTUAL = TokenUsage(uncached_input=10, output=2)
CHARGE = Usage(turns=1, tokens=12, cost_usd=Decimal("0.000014"))


def content(text: str) -> ModelContent:
    return ModelContent(text=text, reasoning=None, tool_calls=(), stop_reason="end_turn")


def gateway(root: Path, limit_ms: int = 100) -> RunGateway:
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
        input_ceiling=50,
        max_output=10,
        rates=PriceCard.model_validate({"standard": {"uncached_input": 1, "output": 2}}),
    )
    log = RunLog(root, "worker", EventIndex(root))
    return RunGateway(log, "worker", ledger, timer, clock, model)


def never_send(model: str, deadline: Deadline) -> Reply:
    pytest.fail("provider called despite an exhausted budget")


def test_reserve_before_send_and_settle_before_next_call(tmp_path: Path) -> None:
    run = gateway(tmp_path)

    def send(model: str, deadline: Deadline) -> Reply:
        assert run.budget.usage("worker") == run.budget.usage() == HELD
        assert model == "test-model"
        assert [deadline.left(), deadline.left()] == [0.095, 0.094]
        return Reply(content("done"), ACTUAL)

    call = run.call(BOUNDS, send)
    assert call.reply == Reply(content("done"), ACTUAL)
    assert call.charge == run.budget.usage() == CHARGE
    assert call.started_at == 100.002
    assert call.duration_ms == 4  # one tick per reading, two of them by the deadline
    run.call(BOUNDS, lambda model, timeout: Reply(content("again"), ACTUAL))
    assert run.budget.usage() == CHARGE + CHARGE
    with pytest.raises(BudgetExceeded, match="turns"):
        run.call(BOUNDS, never_send)
    reopened = RunLog(tmp_path, "worker", EventIndex(tmp_path))
    first, second = reopened.read_entries()
    assert isinstance(first, ModelTurn) and isinstance(second, ModelTurn)
    assert (first.turn, second.turn, reopened.next_step) == (0, 1, 0)
    assert (first.role, first.provider, first.model) == ("worker", "test", "test-model")
    assert (first.started_at, first.duration_ms) == (call.started_at, call.duration_ms)
    assert first.usage == ACTUAL
    assert not first.charge_is_reservation
    assert (first.charged_tokens, first.cost_usd) == (CHARGE.tokens, CHARGE.cost_usd)
    assert reopened.read_content(first) == call.reply.content
    assert reopened.read_content(second) == content("again")
    assert reopened.verify() == event_hash(second)


@pytest.mark.parametrize("limit_ms", [0, 4])
def test_expired_before_dispatch_costs_nothing(tmp_path: Path, limit_ms: int) -> None:
    run = gateway(tmp_path, limit_ms)
    with pytest.raises(BudgetExceeded, match="wall_time_ms"):
        run.call(BOUNDS, never_send)
    assert run.budget.usage() == run.budget.usage("worker") == Usage()
    assert run.log.read_entries() == []


def test_cancelled_receipt_cannot_be_refunded_again(tmp_path: Path) -> None:
    run = gateway(tmp_path)
    receipt = run.budget.reserve("worker", BOUNDS, run.model.rates)
    run.budget.cancel_before_dispatch(receipt)
    with pytest.raises(ValueError, match="reservation"):
        run.budget.cancel_before_dispatch(receipt)
    with pytest.raises(ValueError, match="reservation"):
        run.budget.settle(receipt, ACTUAL)
    assert run.budget.usage() == Usage()


def test_an_undispatched_request_cancels_the_reservation(tmp_path: Path) -> None:
    run = gateway(tmp_path)

    def refuse(model: str, deadline: Deadline) -> Reply:
        raise UndispatchedRequest("request exceeds the reserved input ceiling")

    with pytest.raises(UndispatchedRequest, match="reserved input ceiling"):
        run.call(BOUNDS, refuse)
    assert run.budget.usage() == Usage()
    assert run.log.read_entries() == []


def test_provider_error_is_not_retried_or_refunded(tmp_path: Path) -> None:
    run = gateway(tmp_path)
    attempts = 0

    def fail(model: str, deadline: Deadline) -> Reply:
        nonlocal attempts
        attempts += 1
        raise TimeoutError("no reply")

    with pytest.raises(TimeoutError, match="no reply"):
        run.call(BOUNDS, fail)
    assert attempts == 1
    assert run.log.read_entries() == []
    assert run.budget.usage() == HELD
    # One tick per clock reading: the last deadline check, then the end of the call.
    assert run.budget.held("worker") == Held(1, HELD.tokens, HELD.cost_usd, unreturned_ms=2)
    with pytest.raises(BudgetExceeded, match="tokens"):
        run.call(BOUNDS, never_send)


def test_unknown_usage_keeps_full_charge(tmp_path: Path) -> None:
    run = gateway(tmp_path)
    call = run.call(BOUNDS, lambda model, timeout: Reply(content("done"), None))
    assert call.reply.usage is None
    assert call.charge == run.budget.usage() == HELD
    assert run.budget.held("worker") == Held(1, HELD.tokens, HELD.cost_usd)  # it did return
    (entry,) = run.log.read_entries()
    assert isinstance(entry, ModelTurn) and entry.usage is None
    assert entry.charge_is_reservation
    assert (entry.charged_tokens, entry.cost_usd) == (HELD.tokens, HELD.cost_usd)


def test_late_reply_is_charged_and_retained_but_not_returned_as_success(tmp_path: Path) -> None:
    run = gateway(tmp_path, 6)
    request = ModelContent(
        text="Checking.",
        reasoning="Summary",
        stop_reason="tool_use",
        tool_calls=(RequestedTool(call_id="a", name="list_dir", args={"path": "docs"}),),
    )
    with pytest.raises(LateReply) as error:
        run.call(BOUNDS, lambda model, timeout: Reply(request, ACTUAL))
    assert error.value.dimension == "wall_time_ms"
    assert error.value.call.reply == Reply(request, ACTUAL)
    assert error.value.call.charge == run.budget.usage() == CHARGE
    (entry,) = run.log.read_entries()
    assert isinstance(entry, ModelTurn)
    assert run.log.read_content(entry) == request
    assert run.log.next_step == 0


def test_gateway_cannot_send_during_tool_execution(tmp_path: Path) -> None:
    run = gateway(tmp_path)
    with run.timer.local_tool(), pytest.raises(RuntimeError, match="already running"):
        run.call(BOUNDS, never_send)
    assert run.budget.usage() == Usage()


def test_overrun_is_logged_before_stopping(tmp_path: Path) -> None:
    run = gateway(tmp_path)
    usage = TokenUsage(uncached_input=51, output=10)
    with pytest.raises(ReservationExceeded):
        run.call(BOUNDS, lambda model, timeout: Reply(content("overrun"), usage))
    (entry,) = run.log.read_entries()
    assert isinstance(entry, ModelTurn) and entry.usage == usage
    assert entry.cost_usd == run.budget.usage().cost_usd > HELD.cost_usd
    assert entry.charged_tokens == 61
    with pytest.raises(RuntimeError, match="experiment stopped"):
        run.call(BOUNDS, never_send)


def test_unpriced_reply_keeps_reported_usage_separate_from_reservation(tmp_path: Path) -> None:
    run = gateway(tmp_path)
    usage = TokenUsage(uncached_input=5, cache_read=2, output=1)
    with pytest.raises(ValueError, match="cache_read"):
        run.call(BOUNDS, lambda model, timeout: Reply(content("done"), usage))
    (entry,) = run.log.read_entries()
    assert isinstance(entry, ModelTurn) and entry.usage == usage
    assert entry.unpriced_usage and entry.charge_is_reservation
    assert (entry.charged_tokens, entry.cost_usd) == (HELD.tokens, HELD.cost_usd)
    assert run.log.verify() == event_hash(entry)
    assert run.budget.usage() == HELD
    with pytest.raises(RuntimeError, match="experiment stopped"):
        run.call(BOUNDS, never_send)


def test_failed_log_write_does_not_return_or_refund_reply(tmp_path: Path) -> None:
    run = gateway(tmp_path)
    run.log.directory.mkdir()
    run.log.blobs_path.touch()
    with pytest.raises(OSError):
        run.call(BOUNDS, lambda model, timeout: Reply(content("done"), ACTUAL))
    assert run.budget.usage() == CHARGE
    assert run.log.read_entries() == []


def test_reopening_truncated_log_blocks_dispatch(tmp_path: Path) -> None:
    run = gateway(tmp_path)
    run.call(BOUNDS, lambda model, timeout: Reply(content("done"), ACTUAL))
    run.log.events_path.write_bytes(b"")
    reopened = gateway(tmp_path)
    with pytest.raises(ChainError):
        reopened.call(BOUNDS, never_send)
    assert reopened.budget.usage() == Usage()
