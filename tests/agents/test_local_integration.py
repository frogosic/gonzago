"""Offline Acme worker runs. Only the local HTTP response is simulated."""

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import httpx2
import pytest

from gonzago.agents.budget import ExperimentBudget, Limits, Usage
from gonzago.agents.catalogue import ModelPrice
from gonzago.agents.gateway import RunGateway
from gonzago.agents.local.worker import run_local_worker
from gonzago.agents.timer import RunTimer
from gonzago.events.index import EventIndex
from gonzago.events.schema import Event, ModelTurn
from gonzago.events.store import RunLog
from gonzago.grading.grader import grade_run
from gonzago.sandbox.clock import FakeClock
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.acme_software.scenario import AcmeSoftware

MODEL = "local-offline"
BASE = "http://127.0.0.1:11434/v1"
SEED = 0
_BLOCKED_ENV = (
    "OPENAI_BASE_URL",
    "OPENAI_CUSTOM_HEADERS",
    "OPENAI_ADMIN_KEY",
    "OPENAI_ORG_ID",
    "OPENAI_PROJECT_ID",
)
PRICE = ModelPrice.model_validate(
    {
        "provider": "local",
        "model": MODEL,
        "source": "self-hosted",
        "checked": date(2026, 12, 22),
        "input_ceiling": 200_000,
        "max_output": 8192,
        "rates": {"standard": {"uncached_input": 0, "output": 0, "cache_read": 0}},
    }
)


def _usage(prompt_tokens: int) -> dict[str, object]:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": 50,
        "total_tokens": prompt_tokens + 50,
    }


def _response(requests: int, tool_calls: list[object], prompt_tokens: int) -> dict[str, object]:
    return {
        "id": f"cmpl_{requests}",
        "object": "chat.completion",
        "created": 1,
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": None, "tool_calls": tool_calls},
            }
        ],
        "usage": _usage(prompt_tokens),
    }


def test_invoice_run_from_chat_request_to_saved_grade(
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
    gateway = RunGateway(log, "worker", ledger, timer, clock, PRICE)
    requests: list[bytes] = []
    lookup = {
        "id": "lookup",
        "type": "function",
        "function": {
            "name": "call_mcp_tool",
            "arguments": '{"args":{"month":"2026-11"},"name":"list_invoices"}',
        },
    }

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request.content)
        payload = json.loads(request.content)
        messages = payload["messages"]
        assert str(request.url) == "http://127.0.0.1:11434/v1/chat/completions"
        assert payload["model"] == MODEL
        assert payload["stream"] is False
        assert "service_tier" not in payload
        assert payload["max_tokens"] == 256
        assert task.check.encode() not in request.content
        assert b'"total_cents"' in request.content
        prompt = messages[0]
        assert prompt["content"].startswith(task.prompt)
        if len(requests) == 1:
            assert messages == [prompt]
            tool_calls: list[object] = [lookup]
            prompt_tokens = 500
        else:
            assert len(requests) == 2
            assistant, result = messages[1], messages[2]
            assert assistant["role"] == "assistant"
            (call,) = assistant["tool_calls"]
            assert call["id"] == lookup["id"] and call["type"] == "function"
            assert call["function"] == lookup["function"]
            assert result["role"] == "tool" and result["tool_call_id"] == "lookup"
            invoices = json.loads(result["content"])["result"]["invoices"]
            total = sum(row["amount_cents"] for row in invoices if row["status"] == "unpaid")
            prompt_tokens = 5000
            tool_calls = [
                {
                    "id": "final",
                    "type": "function",
                    "function": {
                        "name": "submit_report",
                        "arguments": json.dumps(
                            {
                                "text": f"Unpaid November invoices total {total} cents.",
                                "answer": {"total_cents": total},
                            }
                        ),
                    },
                }
            ]
        return httpx2.Response(200, json=_response(len(requests), tool_calls, prompt_tokens))

    result = run_local_worker(
        task,
        gateway,
        tools,
        base_url=BASE,
        api_key="invalid-test-placeholder",
        max_output_tokens=256,
        transport=httpx2.MockTransport(respond),
    )
    expected = Usage(tool_calls=2, turns=2, tokens=5600, cost_usd=Decimal(0))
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
    (first_turn,) = [entry for entry in entries if isinstance(entry, ModelTurn)][:1]
    assert first_turn.provider == "local" and first_turn.model == MODEL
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
