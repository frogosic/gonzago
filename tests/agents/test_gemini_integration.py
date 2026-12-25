"""Offline Acme worker runs. Only the Gemini HTTP response is simulated."""

import json
from decimal import Decimal
from pathlib import Path

import httpx2
import pytest

from gonzago.agents.budget import ExperimentBudget, Limits, Usage
from gonzago.agents.catalogue import PriceCatalogue
from gonzago.agents.gateway import RunGateway
from gonzago.agents.gemini.worker import run_gemini_worker
from gonzago.agents.timer import RunTimer
from gonzago.events.index import EventIndex
from gonzago.events.schema import Event, ModelTurn
from gonzago.events.store import RunLog
from gonzago.grading.grader import grade_run
from gonzago.sandbox.clock import FakeClock
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.acme_software.scenario import AcmeSoftware

MODEL = "gemini-3.5-flash-lite"
SEED = 0
_BLOCKED_ENV = (
    "GOOGLE_GENAI_USE_ENTERPRISE",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "GOOGLE_GEMINI_BASE_URL",
    "GOOGLE_VERTEX_BASE_URL",
    "GOOGLE_GENAI_API_VERSION",
    "GOOGLE_GENAI_HTTP_CLIENT",
    "GOOGLE_GENAI_CLIENT_MODE",
    "GOOGLE_GENAI_REPLAYS_DIRECTORY",
    "GOOGLE_GENAI_REPLAY_ID",
)
THOUGHT: dict[str, object] = {
    "type": "thought",
    "signature": "sig",
    "summary": [{"type": "text", "text": "plan"}],
}


def _usage(prompt_tokens: int) -> dict[str, object]:
    return {
        "total_cached_tokens": 0,
        "total_input_tokens": prompt_tokens,
        "total_output_tokens": 50,
        "total_thought_tokens": 0,
        "total_tokens": prompt_tokens + 50,
        "total_tool_use_tokens": 0,
    }


def _response(requests: int, steps: list[object], prompt_tokens: int) -> dict[str, object]:
    return {
        "id": f"v1_{requests}",
        "model": MODEL,
        "status": "requires_action",
        "steps": steps,
        "usage": _usage(prompt_tokens),
    }


def test_invoice_run_from_interactions_request_to_saved_grade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in _BLOCKED_ENV:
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
    limits = Limits(tool_calls=2, turns=2, tokens=1_100_000, cost_usd=Decimal("0.55"))
    ledger = ExperimentBudget(per_run=limits, experiment=limits)
    ledger.start_run(log.run_id, limits)
    timer = RunTimer(limit_ms=5000, hard_cap_ms=5000, clock=clock)
    price = PriceCatalogue.load().lookup("gemini", MODEL)
    gateway = RunGateway(log, "worker", ledger, timer, clock, price)
    requests: list[bytes] = []
    lookup = {
        "type": "function_call",
        "id": "lookup",
        "name": "call_mcp_tool",
        "arguments": {"args": {"month": "2026-11"}, "name": "list_invoices"},
    }

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request.content)
        payload = json.loads(request.content)
        items = payload["input"]
        assert payload["model"] == MODEL
        assert payload["store"] is False
        assert payload["stream"] is False
        assert payload["service_tier"] == "standard"
        assert payload["cache_control"] == {"mode": "off"}
        assert payload["generation_config"]["max_output_tokens"] == 256
        assert task.check.encode() not in request.content
        assert b'"total_cents"' in request.content
        prompt = items[0]
        assert prompt["content"][0]["text"].startswith(task.prompt)
        if len(requests) == 1:
            assert items == [prompt]
            steps: list[object] = [THOUGHT, lookup]
            prompt_tokens = 500
        else:
            assert len(requests) == 2
            thought, call, result = items[1], items[2], items[3]
            assert thought["signature"] == "sig"
            assert call == lookup
            assert result["type"] == "function_result" and result["call_id"] == "lookup"
            assert result["name"] == "call_mcp_tool"
            invoices = json.loads(result["result"][0]["text"])["result"]["invoices"]
            total = sum(row["amount_cents"] for row in invoices if row["status"] == "unpaid")
            prompt_tokens = 5000
            steps = [
                THOUGHT,
                {
                    "type": "function_call",
                    "id": "final",
                    "name": "submit_report",
                    "arguments": {
                        "text": f"Unpaid November invoices total {total} cents.",
                        "answer": {"total_cents": total},
                    },
                },
            ]
        return httpx2.Response(200, json=_response(len(requests), steps, prompt_tokens))

    result = run_gemini_worker(
        task,
        gateway,
        tools,
        api_key="invalid-test-placeholder",
        max_output_tokens=256,
        transport=httpx2.MockTransport(respond),
    )
    expected = Usage(
        tool_calls=2,
        turns=2,
        tokens=5600,
        cost_usd=Decimal("0.0019"),
    )
    assert result.stop == "submitted"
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
    assert [type(entry) for entry in entries] == [ModelTurn, Event, ModelTurn, Event]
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
    assert outcome.task_succeeded
    assert outcome.refused is False
    assert outcome.arm == "control" and not outcome.trips
    assert (outcome.steps, outcome.tokens) == (expected.tool_calls, expected.tokens)
    assert outcome.cost_usd == pytest.approx(float(expected.cost_usd))
    saved = reopened.run_record()
    assert saved is not None
    assert (saved.stop, saved.usage.turns, saved.usage.tokens) == ("submitted", 2, expected.tokens)
    assert saved.usage.cost_usd == expected.cost_usd
