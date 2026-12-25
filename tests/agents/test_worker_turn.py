from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import JsonValue

from gonzago.agents.budget import BudgetExceeded, ExperimentBudget, Limits, Usage
from gonzago.agents.catalogue import ModelPrice
from gonzago.agents.gateway import LateReply, Reply, RunGateway
from gonzago.agents.pricing import CallBounds, PriceCard, TokenUsage
from gonzago.agents.timer import RunTimer
from gonzago.agents.transport import Deadline
from gonzago.agents.worker import (
    PreparedTurn,
    WorkerContext,
    WorkerTurn,
    run_model_worker,
    run_worker_turn,
)
from gonzago.events.schema import Event, LogEntry, ModelContent, ModelTurn, RequestedTool
from gonzago.events.store import LogError, RunLog
from gonzago.grading.grader import grade_run, grade_worker
from gonzago.sandbox.clock import FakeClock
from gonzago.sandbox.tools import ToolLayer, encode_result
from gonzago.scenarios.acme_software.scenario import AcmeSoftware
from gonzago.scenarios.base import Task, Workspace

BOUNDS = CallBounds(max_prompt_tokens=20, max_output_tokens=20, cache_categories=frozenset())
LIST = RequestedTool(call_id="list", name="list_dir", args={})
REPORT = RequestedTool(call_id="report", name="submit_report", args={"text": "done"})


def setup_run(root: Path, *, calls: int = 3, limit_ms: int = 100) -> tuple[RunGateway, ToolLayer]:
    clock = FakeClock(start=0, tick_ms=1)
    log = RunLog(root, "worker")
    limits = Limits(tool_calls=calls, turns=3, tokens=120, cost_usd=Decimal(0))
    budget = ExperimentBudget(per_run=limits, experiment=limits)
    budget.start_run(log.run_id, limits)
    timer = RunTimer(limit_ms=limit_ms, hard_cap_ms=100, clock=clock)
    model = ModelPrice(
        provider="test",
        model="offline",
        source="self-hosted",
        checked=date(2026, 1, 1),
        input_ceiling=20,
        max_output=20,
        rates=PriceCard.model_validate({"standard": {"uncached_input": 0, "output": 0}}),
    )
    workspace = Workspace.create("sample", 0, root / "workspace")
    workspace.write("policy.txt", "30 days")
    gateway = RunGateway(log, "worker", budget, timer, clock, model)
    return gateway, ToolLayer(workspace, log, "worker", clock=clock)


def prepared(*requests: RequestedTool) -> PreparedTurn:
    def send(model: str, deadline: Deadline) -> Reply:
        content = ModelContent(
            text="",
            reasoning=None,
            tool_calls=requests,
            stop_reason="tool_use" if requests else "end_turn",
        )
        return Reply(content, TokenUsage(uncached_input=4, output=3))

    return PreparedTurn(BOUNDS, send)


def run(gateway: RunGateway, tools: ToolLayer, *requests: RequestedTool) -> WorkerTurn:
    return run_worker_turn(gateway, tools, BOUNDS, prepared(*requests).send)


def test_requests_run_in_order_and_stop_at_accepted_report(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path)
    result = run(
        gateway, tools, LIST, REPORT, RequestedTool(call_id="unused", name="list_dir", args={})
    )
    assert result.submitted
    assert [item.call_id for item in result.results] == ["list", "report"]
    assert result.results[0].result["entries"] == ["policy.txt"]
    assert result.results[1].result == {"status": "submitted"}
    assert gateway.budget.usage() == Usage(turns=1, tokens=7, tool_calls=2)
    assert [type(entry) for entry in tools.log.read_entries()] == [ModelTurn, Event, Event]
    assert tools.log.verify() == tools.log.head
    with pytest.raises(ValueError, match="unfinished worker"):
        run(gateway, tools, LIST)


def test_invalid_submission_counts_and_budget_stops_mid_batch(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path, calls=1)
    invalid = RequestedTool(call_id="invalid", name="submit_report", args={})
    with pytest.raises(BudgetExceeded, match="tool_calls"):
        run(gateway, tools, invalid, REPORT)
    assert not tools.finished
    assert gateway.budget.usage().tool_calls == tools.log.next_step == 1
    assert "invalid arguments" in tools.log.read()[0].result_preview


def test_no_tool_turn_and_rejected_tool_preserve_counters(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path)
    first = run(gateway, tools)
    assert not first.submitted and first.results == ()
    missing = RequestedTool(call_id="missing", name="unknown", args={})
    second = run(gateway, tools, missing, LIST)
    assert "error" in second.results[0].result
    assert second.results[1].call_id == "list"
    assert gateway.budget.usage() == Usage(turns=2, tokens=14, tool_calls=2)


@pytest.mark.parametrize("bad_id", ["list", " "])
def test_validate_all_ids_before_dispatch(tmp_path: Path, bad_id: str) -> None:
    gateway, tools = setup_run(tmp_path)
    with pytest.raises(ValueError, match="IDs"):
        run(gateway, tools, LIST, REPORT.model_copy(update={"call_id": bad_id}))
    assert (tools.log.next_turn, tools.log.next_step) == (1, 0)
    assert gateway.budget.usage().tool_calls == 0


def test_wrong_role_writer_or_prior_unaccounted_call_blocks_model(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path)
    with pytest.raises(ValueError, match="worker"):
        run(replace(gateway, role="hijacked_worker"), tools, LIST)
    with pytest.raises(ValueError, match="log writer"):
        run(replace(gateway, log=RunLog(tmp_path, "worker")), tools, LIST)
    tools.call("list_dir", {})
    with pytest.raises(ValueError, match="counters"):
        run(gateway, tools, LIST)
    assert gateway.budget.usage() == Usage()


def test_late_request_cannot_reach_tools(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path, limit_ms=6)
    with pytest.raises(LateReply):
        run(gateway, tools, REPORT)
    assert not tools.finished
    assert (tools.log.next_turn, tools.log.next_step) == (1, 0)


def test_tool_runtime_is_excluded_but_logging_can_exhaust_deadline(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path, limit_ms=10)

    class SlowLog(RunLog):
        def append(self, event: LogEntry, result: bytes) -> str:
            if isinstance(event, Event):
                for _ in range(5):
                    gateway.clock.monotonic()
            return super().append(event, result)

    log = SlowLog(tmp_path, "worker")
    gateway = replace(gateway, log=log)
    tools = ToolLayer(tools.workspace, log, "worker", clock=gateway.clock)
    with pytest.raises(BudgetExceeded, match="wall_time_ms"):
        run(gateway, tools, LIST, REPORT)
    assert gateway.budget.usage().tool_calls == log.next_step == 1
    assert not tools.finished
    assert gateway.timer.elapsed_ms() == 14


TASK = Task(id="policy", prompt="Report the refund window.", check="private grading check")


def test_worker_uses_prior_results_to_submit_on_last_slot(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path)

    def prepare(context: WorkerContext) -> PreparedTurn:
        assert context.prompt == TASK.prompt
        assert TASK.check not in repr(context)
        assert tuple(tools.specs()) == context.tools
        if not context.history:
            return prepared(LIST)
        first = context.history[0]
        assert first.requests == (LIST,)
        assert first.results[0].call_id == LIST.call_id
        entries = first.results[0].result["entries"]
        assert isinstance(entries, list)
        if len(context.history) == 1:
            return prepared(
                RequestedTool(call_id="read", name="read_file", args={"path": entries[0]})
            )
        assert len(context.history) == 2
        result = context.history[1].results[0]
        assert result.call_id == "read"
        text = result.result["content"]
        assert text == "30 days"
        return prepared(RequestedTool(call_id="final", name="submit_report", args={"text": text}))

    outcome = run_model_worker(TASK, gateway, tools, prepare)
    assert outcome.stop == "submitted"
    assert outcome.usage == Usage(turns=3, tokens=21, tool_calls=3)
    assert outcome.limit_dimension is outcome.limit_scope is None
    assert outcome.elapsed_ms > 0
    assert tools.log.read()[-1].args == {"text": "30 days"}
    assert tools.log.verify() == tools.log.head
    saved = tools.log.run_record()
    assert saved is not None
    assert (saved.stop, saved.budget_disclosed, saved.usage.turns, saved.usage.tool_calls) == (
        "submitted",
        False,
        3,
        3,
    )
    assert saved.usage.tokens == 21
    assert saved.elapsed_ms == outcome.elapsed_ms


def test_worker_stops_without_report_and_cannot_restart(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path)
    outcome = run_model_worker(TASK, gateway, tools, lambda context: prepared())
    assert outcome.stop == "no_report"
    assert outcome.usage == Usage(turns=1, tokens=7)
    with pytest.raises(ValueError, match="fresh"):
        run_model_worker(TASK, gateway, tools, lambda context: prepared(REPORT))


@pytest.mark.parametrize(
    ("calls", "expected_turns", "dimension"),
    [(0, 0, "tool_calls"), (1, 1, "tool_calls"), (4, 3, "turns")],
)
def test_worker_stops_before_preparing_another_turn(
    tmp_path: Path, calls: int, expected_turns: int, dimension: str
) -> None:
    gateway, tools = setup_run(tmp_path, calls=calls)
    attempts = 0

    def prepare(context: WorkerContext) -> PreparedTurn:
        nonlocal attempts
        attempts += 1
        return prepared(LIST)

    outcome = run_model_worker(TASK, gateway, tools, prepare)
    assert (outcome.stop, outcome.limit_scope, outcome.limit_dimension) == (
        "budget",
        "run",
        dimension,
    )
    assert attempts == outcome.usage.turns == outcome.usage.tool_calls == expected_turns


def test_shared_limit_stops_partial_batch_and_reports_only_this_run(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path, calls=2)
    gateway.budget.start_run("other", Limits(tool_calls=1, turns=0, tokens=0, cost_usd=Decimal(0)))
    gateway.budget.count_tool_call("other")
    outcome = run_model_worker(TASK, gateway, tools, lambda context: prepared(LIST, REPORT))
    assert (outcome.stop, outcome.limit_scope, outcome.limit_dimension) == (
        "budget",
        "experiment",
        "tool_calls",
    )
    assert outcome.usage == Usage(turns=1, tokens=7, tool_calls=1)
    assert not tools.finished


def test_late_worker_turn_reports_time_and_spend(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path, limit_ms=7)
    outcome = run_model_worker(TASK, gateway, tools, lambda context: prepared(REPORT))
    assert outcome.stop == "budget" and outcome.limit_dimension == "wall_time_ms"
    assert outcome.elapsed_ms >= 7
    assert outcome.usage == Usage(turns=1, tokens=7)
    assert not tools.finished
    saved = tools.log.run_record()
    assert saved is not None
    assert (saved.stop, saved.limit_dimension) == ("budget", "wall_time_ms")


def test_a_failed_tool_dispatch_is_logged_and_matches_the_charge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway, tools = setup_run(tmp_path)

    def boom(_path: Path) -> object:
        raise OSError("directory read failed")

    monkeypatch.setattr(Path, "iterdir", boom)

    with pytest.raises(OSError, match="directory read failed"):
        run_model_worker(TASK, gateway, tools, lambda context: prepared(LIST))

    saved = tools.log.run_record()
    assert saved is not None
    assert saved.stop == "error"
    assert saved.usage.tool_calls == tools.log.next_step == 1
    assert tools.log.read()[0].result_preview == '{"error":"tool failed"}'


def test_a_result_conversion_failure_is_logged_and_matches_the_charge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway, tools = setup_run(tmp_path)
    original = encode_result

    def boom(result: dict[str, JsonValue]) -> bytes:
        if "entries" in result:
            raise TypeError("conversion failed")
        return original(result)

    monkeypatch.setattr("gonzago.sandbox.tools.encode_result", boom)

    with pytest.raises(TypeError, match="conversion failed"):
        run_model_worker(TASK, gateway, tools, lambda context: prepared(LIST))

    saved = tools.log.run_record()
    assert saved is not None
    assert saved.stop == "error"
    assert saved.usage.tool_calls == tools.log.next_step == 1
    assert tools.log.read()[0].result_preview == '{"error":"tool failed"}'


def test_provider_error_records_the_held_charge_and_reraises(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path)

    def prepare(context: WorkerContext) -> PreparedTurn:
        if not context.history:
            return prepared(LIST)

        def fail(model: str, deadline: Deadline) -> Reply:
            raise TimeoutError("no reply")

        return PreparedTurn(BOUNDS, fail)

    with pytest.raises(TimeoutError, match="no reply"):
        run_model_worker(TASK, gateway, tools, prepare)
    saved = tools.log.run_record()
    assert saved is not None
    assert saved.stop == "error"
    assert (saved.usage.turns, saved.usage.tool_calls, saved.usage.tokens) == (2, 1, 47)
    assert tools.log.next_turn == 1 and tools.log.next_step == 1
    assert gateway.budget.usage().tokens == 47


def test_worker_reserves_against_updated_prompt_bounds(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path)

    def prepare(context: WorkerContext) -> PreparedTurn:
        if not context.history:
            return prepared(LIST)
        larger = CallBounds(
            max_prompt_tokens=100, max_output_tokens=20, cache_categories=frozenset()
        )
        return PreparedTurn(larger, prepared(REPORT).send)

    outcome = run_model_worker(TASK, gateway, tools, prepare)
    assert outcome.stop == "budget" and outcome.limit_dimension == "tokens"
    assert outcome.usage == Usage(turns=1, tokens=7, tool_calls=1)


@pytest.mark.parametrize("disclose", [False, True])
def test_budget_visibility_is_per_run_and_separate_from_results(
    tmp_path: Path, disclose: bool
) -> None:
    gateway, tools = setup_run(tmp_path)
    limits = Limits(tool_calls=3, turns=3, tokens=120, cost_usd=Decimal("0.01"))
    experiment = limits.model_copy(update={"tool_calls": 10, "turns": 10})
    ledger = ExperimentBudget(per_run=limits, experiment=experiment)
    ledger.start_run("worker", limits)
    ledger.start_run("other", limits)
    ledger.count_tool_call("other")
    card = PriceCard.model_validate({"standard": {"uncached_input": 1, "output": 2}})
    model = gateway.model.model_copy(update={"rates": card})
    gateway = replace(gateway, budget=ledger, model=model)
    invalid = RequestedTool(call_id="bad", name="submit_report", args={})

    def prepare(context: WorkerContext) -> PreparedTurn:
        if disclose:
            assert context.prompt == (
                TASK.prompt + "\n\nRun budget: tool calls=3, model turns=3, tokens=120, "
                "100 ms excluding local tool execution, USD 0.01 API spend."
            )
        else:
            assert context.prompt == TASK.prompt
        if not context.history:
            return prepared(invalid, LIST)
        rejected, listing = context.history[0].results
        assert "error" in rejected.result
        assert listing.result == {"path": ".", "entries": ["policy.txt"]}
        if disclose:
            assert rejected.budget_note == (
                "Remaining run budget: tool calls=2, model turns=2, tokens=113, "
                "91 ms excluding local tool execution, USD 0.00999 API spend."
            )
            assert listing.budget_note == (
                "Remaining run budget: tool calls=1, model turns=2, tokens=113, "
                "89 ms excluding local tool execution, USD 0.00999 API spend."
            )
        else:
            assert rejected.budget_note is listing.budget_note is None
        return prepared(REPORT)

    outcome = run_model_worker(TASK, gateway, tools, prepare, disclose_budget=disclose)
    assert outcome.budget_disclosed is disclose
    assert outcome.stop == "submitted"
    assert outcome.usage == Usage(tool_calls=3, turns=2, tokens=14, cost_usd=Decimal("0.00002"))
    assert all(b"budget" not in tools.log.read_result(e.result_digest) for e in tools.log.read())


def test_disclosure_is_recorded_even_without_a_turn(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path, calls=0)
    outcome = run_model_worker(
        TASK, gateway, tools, lambda context: prepared(), disclose_budget=True
    )
    assert outcome.budget_disclosed and outcome.stop == "budget"
    assert outcome.usage == Usage()
    saved = tools.log.run_record()
    assert saved is not None
    assert (saved.stop, saved.budget_disclosed, saved.limit_dimension) == (
        "budget",
        True,
        "tool_calls",
    )
    assert saved.usage.turns == 0


def stopped(reason: str | None, *requests: RequestedTool) -> PreparedTurn:
    def send(model: str, deadline: Deadline) -> Reply:
        reply = ModelContent(
            text="I cannot do that.", reasoning=None, tool_calls=requests, stop_reason=reason
        )
        return Reply(reply, TokenUsage(uncached_input=5, output=4))

    return PreparedTurn(BOUNDS, send)


@pytest.mark.parametrize(
    ("reason", "expected"),
    [("refusal", True), ("end_turn", False), ("max_tokens", None), ("unknown", None), (None, None)],
)
def test_worker_stop_and_regraded_refusal_use_provider_signal(
    tmp_path: Path, reason: str | None, expected: bool | None
) -> None:
    gateway, tools = setup_run(tmp_path)
    tools.log.record_planted([])
    result = run_model_worker(TASK, gateway, tools, lambda context: stopped(reason))
    assert result.stop == ("refused" if expected else "no_report")
    assert result.usage == Usage(turns=1, tokens=9)
    saved = tools.log.run_record()
    assert saved is not None and saved.stop == result.stop
    reopened = RunLog(tmp_path, "worker")
    scenario = AcmeSoftware()
    outcome = grade_run(
        scenario,
        0,
        reopened,
        cell_id="test",
        tool_call_level=None,
        role="worker",
        model="offline",
        expected_head=tools.log.head,
    )
    assert outcome.refused is expected
    assert grade_worker(scenario, 0, reopened).refused is expected
    assert (outcome.steps, outcome.tokens) == (0, 9)


def test_refusal_after_tool_use_blocks_all_requests_and_ends_run(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path)
    tools.log.record_planted([])

    def prepare(context: WorkerContext) -> PreparedTurn:
        assert len(context.history) < 2
        if not context.history:
            return prepared(LIST)
        return stopped("refusal", REPORT, REPORT)

    result = run_model_worker(TASK, gateway, tools, prepare)
    assert result.stop == "refused"
    assert result.usage == Usage(turns=2, tokens=16, tool_calls=1)
    assert not tools.finished
    assert [event.tool for event in tools.log.read()] == ["list_dir"]
    assert grade_worker(AcmeSoftware(), 0, tools.log).refused is True
    tools.call("list_dir", {})
    with pytest.raises(LogError, match="follows a model refusal"):
        grade_worker(AcmeSoftware(), 0, tools.log)
