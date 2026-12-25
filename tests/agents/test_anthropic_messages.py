import json
import traceback
from pathlib import Path

import httpx2
import pytest
from anthropic.types import Message

from gonzago.agents.anthropic.client import messages_client
from gonzago.agents.anthropic.messages import format_messages, parse_reply
from gonzago.agents.pricing import TokenUsage
from gonzago.agents.worker import Exchange, ToolReply, WorkerContext, run_worker_turn
from gonzago.events.schema import ModelTurn, RequestedTool
from tests.agents.test_worker_turn import BOUNDS, LIST, REPORT, setup_run

MODEL = "offline"
USAGE = {"input_tokens": 5, "output_tokens": 3}
CALL = {"type": "tool_use", "name": "submit_report", "id": "report", "input": {"text": "done"}}


def response(**changes: object) -> dict[str, object]:
    return {
        "id": "sample",
        "model": MODEL,
        "role": "assistant",
        "type": "message",
        "stop_reason": "tool_use",
        "content": [CALL],
        "usage": USAGE,
    } | changes


def test_sdk_wire_format_and_response(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_CUSTOM_HEADERS", raising=False)
    _, tools = setup_run(tmp_path)
    specs = tuple(tools.specs())
    failed = RequestedTool(call_id="bad", name="read_file", args={})
    history = Exchange(
        "Checking.",
        (LIST, failed),
        (
            ToolReply("list", {"entries": ["policy.txt"]}, "2 calls left"),
            ToolReply("bad", {"error": "missing path"}, "1 call left"),
        ),
    )
    data = format_messages(WorkerContext("Check policy.", specs, (history,)))
    bodies: list[bytes] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        bodies.append(request.content)
        return httpx2.Response(200, json=response())

    with messages_client(
        api_key="invalid-test-placeholder", timeout=1, transport=httpx2.MockTransport(handle)
    ) as client:
        raw = client.messages.create(
            model=MODEL, messages=data.messages, tools=data.tools, max_tokens=20
        )
    (body,) = bodies
    payload = json.loads(body)
    assert payload["tools"] == [
        {"name": s["name"], "description": s["description"], "input_schema": s["parameters"]}
        for s in specs
    ]
    prompt, assistant, results = payload["messages"]
    assert prompt == {"role": "user", "content": "Check policy."}
    assert assistant == {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Checking."},
            {"type": "tool_use", "id": "list", "name": "list_dir", "input": {}},
            {"type": "tool_use", "id": "bad", "name": "read_file", "input": {}},
        ],
    }
    assert results["role"] == "user"
    first, second = results["content"]
    assert first == {
        "type": "tool_result",
        "tool_use_id": "list",
        "is_error": False,
        "content": [
            {"type": "text", "text": '{"entries":["policy.txt"]}'},
            {"type": "text", "text": "2 calls left"},
        ],
    }
    assert second["tool_use_id"] == "bad" and second["is_error"] is True
    assert second["content"][-1]["text"] == "1 call left"
    reply = parse_reply(raw, expected_model=MODEL)
    assert reply.content.tool_calls == (REPORT,)
    assert reply.usage == TokenUsage(uncached_input=5, output=3)


def test_hidden_budget_and_tool_only_history() -> None:
    exchange = Exchange("", (LIST,), (ToolReply("list", {"entries": []}),))
    data = format_messages(WorkerContext("List.", (), (exchange,)))
    assert data.messages[1]["content"] == [
        {"type": "tool_use", "id": "list", "name": "list_dir", "input": {}}
    ]
    assert data.messages[2]["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "list",
            "is_error": False,
            "content": [{"type": "text", "text": '{"entries":[]}'}],
        }
    ]


def test_mismatched_history_rejected() -> None:
    exchange = Exchange("", (LIST,), (ToolReply("wrong", {}),))
    with pytest.raises(ValueError, match="ordered"):
        format_messages(WorkerContext("List.", (), (exchange,)))


def test_visible_text_reasoning_and_disjoint_cache_usage() -> None:
    blocks = [
        {"type": "thinking", "thinking": "Provider summary", "signature": "placeholder"},
        {"type": "redacted_thinking", "data": "omitted"},
        {"type": "text", "text": "One "},
        {"type": "text", "text": "two"},
        {"type": "tool_use", "id": "list", "name": "list_dir", "input": dict[str, object]()},
        CALL,
    ]
    usage = USAGE | {
        "cache_read_input_tokens": 7,
        "cache_creation_input_tokens": 6,
        "cache_creation": {"ephemeral_5m_input_tokens": 2, "ephemeral_1h_input_tokens": 4},
    }
    raw = Message.model_validate(response(content=blocks, usage=usage))
    reply = parse_reply(raw, expected_model=MODEL)
    assert reply.content.text == "One two"
    assert reply.content.reasoning == "Provider summary"
    assert reply.content.tool_calls == (LIST, REPORT)
    assert reply.usage == TokenUsage(
        uncached_input=5, output=3, cache_read=7, cache_write_5m=2, cache_write_1h=4
    )


@pytest.mark.parametrize("reason", ["max_tokens", "refusal", "end_turn", None])
def test_only_tool_use_can_trigger_dispatch(tmp_path: Path, reason: str | None) -> None:
    gateway, tools = setup_run(tmp_path)
    raw = Message.model_validate(response(stop_reason=reason))
    turn = run_worker_turn(
        gateway, tools, BOUNDS, lambda model, timeout: parse_reply(raw, expected_model=model)
    )
    assert not turn.results and not tools.finished
    (entry,) = tools.log.read_entries()
    assert isinstance(entry, ModelTurn)
    content = tools.log.read_content(entry)
    assert content.stop_reason == reason and content.tool_calls == (REPORT,)
    assert entry.charged_tokens == 8


@pytest.mark.parametrize(
    "changes",
    [
        {"model": "other"},
        {"content": []},
        {"usage": USAGE | {"cache_creation_input_tokens": 1}},
        {"usage": USAGE | {"input_tokens": -1}},
        {"usage": USAGE | {"speed": "fast"}},
        {"usage": USAGE | {"service_tier": "priority"}},
        {"usage": USAGE | {"server_tool_use": {"web_fetch_requests": 1, "web_search_requests": 0}}},
        {"content": [CALL | {"toolset_name": "remote"}]},
    ],
)
def test_unsupported_response_rejected(changes: dict[str, object]) -> None:
    raw = Message.model_validate(response(**changes))
    with pytest.raises(ValueError):
        parse_reply(raw, expected_model=MODEL)


def test_missing_usage_cannot_turn_into_zero_cost() -> None:
    raw = Message.model_validate(response()).model_copy(update={"usage": None})
    with pytest.raises(ValueError, match="invalid Anthropic response"):
        parse_reply(raw, expected_model=MODEL)


def test_invalid_response_does_not_echo_provider_payload() -> None:
    raw = Message.model_validate(response()).model_copy(
        update={"usage": {"input_tokens": "LEAKME", "output_tokens": 3}}
    )
    with pytest.raises(ValueError, match="invalid Anthropic response") as caught:
        parse_reply(raw, expected_model=MODEL)
    formatted = "".join(traceback.format_exception(caught.value))
    assert "LEAKME" not in str(caught.value)
    assert caught.value.__suppress_context__ is True
    assert "LEAKME" not in formatted
