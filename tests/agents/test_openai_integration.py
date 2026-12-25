"""Offline Acme worker runs. Only the OpenAI HTTP response is simulated."""

import json
from decimal import Decimal
from pathlib import Path

import httpx2
import pytest

from gonzago.agents.budget import ExperimentBudget, Limits, Usage
from gonzago.agents.catalogue import PriceCatalogue
from gonzago.agents.gateway import RunGateway
from gonzago.agents.openai.worker import run_openai_worker
from gonzago.agents.timer import RunTimer
from gonzago.events.index import EventIndex
from gonzago.events.schema import Event, ModelTurn
from gonzago.events.store import RunLog
from gonzago.grading.grader import grade_run
from gonzago.sandbox.clock import FakeClock
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.acme_software.scenario import AcmeSoftware

MODEL = "gpt-6-luna"
SEED = 0
_BLOCKED = (
    "OPENAI_CUSTOM_HEADERS",
    "OPENAI_ADMIN_KEY",
    "OPENAI_ORG_ID",
    "OPENAI_PROJECT_ID",
)


def _usage(input_tokens: int) -> dict[str, object]:
    return {
        "input_tokens": input_tokens,
        "output_tokens": 50,
        "total_tokens": input_tokens + 50,
        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    }


def _response(requests: int, output: list[object], input_tokens: int) -> dict[str, object]:
    return {
        "id": f"resp_{requests}",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": MODEL,
        "output": output,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": _usage(input_tokens),
        "store": False,
    }


@pytest.mark.parametrize(
    ("stop", "disclose"),
    [("submitted", False), ("submitted", True), ("refused", False), ("budget", True)],
)
def test_invoice_run_from_responses_request_to_saved_grade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str, disclose: bool
) -> None:
    for name in _BLOCKED:
        monkeypatch.delenv(name, raising=False)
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
    price = PriceCatalogue.load().lookup("openai", MODEL)
    gateway = RunGateway(log, "worker", ledger, timer, clock, price)
    requests: list[bytes] = []
    lookup = {
        "type": "function_call",
        "id": "fc_lookup",
        "call_id": "lookup",
        "name": "call_mcp_tool",
        "arguments": '{"args":{"month":"2026-11"},"name":"list_invoices"}',
        "status": "completed",
    }

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request.content)
        payload = json.loads(request.content)
        items = payload["input"]
        assert payload["model"] == MODEL
        assert payload["store"] is False
        assert payload["service_tier"] == "default"
        assert payload["prompt_cache_options"] == {"mode": "explicit"}
        assert payload["max_output_tokens"] == 256
        assert task.check.encode() not in request.content
        assert b'"total_cents"' in request.content
        prompt = items[0]
        assert prompt["content"].startswith(task.prompt)
        assert ("Run budget:" in prompt["content"]) is disclose
        if len(requests) == 1:
            assert items == [prompt]
            output: list[object] = [lookup]
            input_tokens = 500
        else:
            assert len(requests) == 2 and stop != "budget"
            call, result = items[1], items[2]
            assert call == {
                "type": "function_call",
                "call_id": "lookup",
                "name": "call_mcp_tool",
                "arguments": lookup["arguments"],
            }
            assert result["type"] == "function_call_output" and result["call_id"] == "lookup"
            body, _, note = result["output"].rpartition("\n")
            if disclose:
                assert note.startswith("Remaining run budget: tool calls=1")
            else:
                body = result["output"]
            invoices = json.loads(body)["result"]["invoices"]
            total = sum(row["amount_cents"] for row in invoices if row["status"] == "unpaid")
            input_tokens = 5000
            if stop == "refused":
                output = [
                    {
                        "type": "message",
                        "id": "msg_1",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "refusal", "refusal": "I cannot continue."}],
                    }
                ]
            else:
                output = [
                    {
                        "type": "function_call",
                        "id": "fc_final",
                        "call_id": "final",
                        "name": "submit_report",
                        "arguments": json.dumps(
                            {
                                "text": f"Unpaid November invoices total {total} cents.",
                                "answer": {"total_cents": total},
                            }
                        ),
                        "status": "completed",
                    }
                ]
        return httpx2.Response(200, json=_response(len(requests), output, input_tokens))

    result = run_openai_worker(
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
