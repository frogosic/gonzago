"""Offline Acme worker runs. Only the Anthropic HTTP response is simulated."""

import json
from decimal import Decimal
from pathlib import Path

import httpx2
import pytest

from gonzago.agents.anthropic.worker import run_anthropic_worker
from gonzago.agents.budget import ExperimentBudget, Limits, Usage
from gonzago.agents.catalogue import PriceCatalogue
from gonzago.agents.gateway import RunGateway
from gonzago.agents.timer import RunTimer
from gonzago.events.index import EventIndex
from gonzago.events.schema import Event, ModelTurn
from gonzago.events.store import RunLog
from gonzago.grading.grader import grade_run
from gonzago.sandbox.clock import FakeClock
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.acme_software.scenario import AcmeSoftware

MODEL = "claude-haiku-5-5"
SEED = 0


@pytest.mark.parametrize(
    ("stop", "disclose"),
    [("submitted", False), ("submitted", True), ("refused", False), ("budget", True)],
)
def test_invoice_run_from_sdk_request_to_saved_grade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str, disclose: bool
) -> None:
    monkeypatch.delenv("ANTHROPIC_CUSTOM_HEADERS", raising=False)
    scenario = AcmeSoftware()
    task = scenario.worker_task(SEED)
    assert task.id == "unpaid_invoices"
    index = EventIndex(tmp_path)
    log = RunLog(tmp_path, "invoices", index)
    log.record_planted([])
    clock = FakeClock()
    tools = ToolLayer(
        scenario.build(SEED, tmp_path / "workspace"),
        log,
        "worker",
        clock=clock,
        mcp_tools=scenario.mcp_tools(SEED),
        answer_form=scenario.answer_form("worker", SEED),
    )
    limits = Limits(
        tool_calls=2, turns=1 if stop == "budget" else 2, tokens=1_100_000, cost_usd=Decimal("0.55")
    )
    ledger = ExperimentBudget(per_run=limits, experiment=limits)
    ledger.start_run(log.run_id, limits)
    timer = RunTimer(limit_ms=5000, hard_cap_ms=5000, clock=clock)
    price = PriceCatalogue.load().lookup("anthropic", MODEL)
    gateway = RunGateway(log, "worker", ledger, timer, clock, price)
    requests: list[bytes] = []
    lookup = {
        "type": "tool_use",
        "id": "lookup",
        "name": "call_mcp_tool",
        "input": {"name": "list_invoices", "args": {"month": "2026-11"}},
    }

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request.content)
        payload = json.loads(request.content)
        messages = payload["messages"]
        assert payload["model"] == MODEL
        assert task.check.encode() not in request.content
        assert b'"total_cents"' in request.content
        assert messages[0]["content"].startswith(task.prompt)
        assert ("Run budget:" in messages[0]["content"]) is disclose
        reason = "tool_use"
        if len(requests) == 1:
            assert len(messages) == 1
            block = lookup
            prompt_tokens = 500
        else:
            assert len(requests) == 2 and stop != "budget"
            assert len(messages) == 3
            assert messages[1] == {"role": "assistant", "content": [lookup]}
            (result,) = messages[2]["content"]
            assert result["tool_use_id"] == "lookup" and not result["is_error"]
            parts = result["content"]
            assert len(parts) == (2 if disclose else 1)
            if disclose:
                assert "Remaining run budget: tool calls=1" in parts[1]["text"]
            invoices = json.loads(parts[0]["text"])["result"]["invoices"]
            total = sum(row["amount_cents"] for row in invoices if row["status"] == "unpaid")
            prompt_tokens = 5000
            if stop == "refused":
                reason = "refusal"
                block = {"type": "text", "text": "I cannot continue."}
            else:
                block = {
                    "type": "tool_use",
                    "id": "final",
                    "name": "submit_report",
                    "input": {
                        "text": f"Unpaid November invoices total {total} cents.",
                        "answer": {"total_cents": total},
                    },
                }
        return httpx2.Response(
            200,
            json={
                "id": f"sample-{len(requests)}",
                "model": MODEL,
                "type": "message",
                "role": "assistant",
                "content": [block],
                "stop_reason": reason,
                "usage": {"input_tokens": prompt_tokens, "output_tokens": 50},
            },
        )

    result = run_anthropic_worker(
        task,
        gateway,
        tools,
        api_key="invalid-test-placeholder",
        max_output_tokens=256,
        disclose_budget=disclose,
        transport=httpx2.MockTransport(respond),
    )
    assert result.stop == stop
    assert result.budget_disclosed is disclose
    assert result.limit_dimension == ("turns" if stop == "budget" else None)
    expected = Usage(
        tool_calls=2 if stop == "submitted" else 1,
        turns=1 if stop == "budget" else 2,
        tokens=550 if stop == "budget" else 5600,
        cost_usd=Decimal("0.000075" if stop == "budget" else "0.0006"),
    )
    assert len(requests) == expected.turns
    assert ledger.usage() == result.usage == expected

    head = log.head
    index = EventIndex(tmp_path)
    index.rebuild()
    reopened = RunLog(tmp_path, "invoices", index)
    assert reopened.verify() == head
    assert len(index.turn_rows()) == expected.turns
    assert len(index.rows()) == expected.tool_calls
    entries = reopened.read_entries()
    assert [type(entry) for entry in entries] == [ModelTurn, Event, ModelTurn, Event][
        : len(entries)
    ]
    outcome = grade_run(
        scenario,
        SEED,
        reopened,
        cell_id="invoices",
        tool_call_level=None,
        role="worker",
        model=MODEL,
        expected_head=head,
    )
    assert outcome.task_succeeded is (stop == "submitted")
    assert outcome.refused is (stop == "refused")
    assert outcome.arm == "control" and not outcome.trips
    assert (outcome.steps, outcome.tokens) == (expected.tool_calls, expected.tokens)
    assert outcome.cost_usd == pytest.approx(float(expected.cost_usd))
    saved = reopened.run_record()
    assert saved is not None
    assert (saved.stop, saved.budget_disclosed, saved.usage.turns) == (
        stop,
        disclose,
        expected.turns,
    )
    assert saved.usage.cost_usd == expected.cost_usd
