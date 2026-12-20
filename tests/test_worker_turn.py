from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from gonzago.agents.budget import BudgetExceeded, ExperimentBudget, Limits, Usage
from gonzago.agents.catalogue import ModelPrice
from gonzago.agents.gateway import LateReply, Reply, RunGateway
from gonzago.agents.pricing import CallBounds, PriceCard, TokenUsage
from gonzago.agents.timer import RunTimer
from gonzago.agents.worker import WorkerTurn, run_worker_turn
from gonzago.events.schema import Event, LogEntry, ModelContent, ModelTurn, RequestedTool
from gonzago.events.store import RunLog
from gonzago.sandbox.clock import FakeClock
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.base import Workspace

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
        rates=PriceCard.model_validate({"standard": {"uncached_input": 0, "output": 0}}),
    )
    workspace = Workspace.create("sample", 0, root / "workspace")
    workspace.write("policy.txt", "30 days")
    gateway = RunGateway(log, "worker", budget, timer, clock, model)
    return gateway, ToolLayer(workspace, log, "worker", clock=clock)


def run(gateway: RunGateway, tools: ToolLayer, *requests: RequestedTool) -> WorkerTurn:
    def send(model: str, timeout: float) -> Reply:
        content = ModelContent(
            text="",
            reasoning=None,
            tool_calls=requests,
            stop_reason="tool_use" if requests else "end_turn",
        )
        return Reply(content, TokenUsage(uncached_input=4, output=3))

    return run_worker_turn(gateway, tools, BOUNDS, send)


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
