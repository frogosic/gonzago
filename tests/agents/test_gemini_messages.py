import json
import traceback
from pathlib import Path
from typing import cast

import httpx2
import pytest
from google.genai.interactions import Interaction

from gonzago.agents.gemini.client import interactions_client
from gonzago.agents.gemini.messages import echo_steps, format_request, parse_reply
from gonzago.agents.pricing import TokenUsage
from gonzago.agents.worker import Exchange, ToolReply, WorkerContext, run_worker_turn
from gonzago.events.schema import ModelTurn, RequestedTool
from tests.agents.test_worker_turn import BOUNDS, LIST, REPORT, setup_run

MODEL = "offline"
USAGE: dict[str, object] = {
    "total_cached_tokens": 0,
    "total_input_tokens": 5,
    "total_output_tokens": 3,
    "total_thought_tokens": 0,
    "total_tokens": 8,
    "total_tool_use_tokens": 0,
}
CALL: dict[str, object] = {
    "type": "function_call",
    "id": "report",
    "name": "submit_report",
    "arguments": {"text": "done"},
}


def response(**changes: object) -> dict[str, object]:
    return {
        "id": "v1_test",
        "model": MODEL,
        "status": "requires_action",
        "steps": [CALL],
        "usage": USAGE,
    } | changes


def test_sdk_wire_format_and_response(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "GOOGLE_GENAI_USE_ENTERPRISE",
        "GOOGLE_GENAI_USE_VERTEXAI",
        "GOOGLE_GEMINI_BASE_URL",
        "GOOGLE_VERTEX_BASE_URL",
        "GOOGLE_GENAI_API_VERSION",
        "GOOGLE_GENAI_HTTP_CLIENT",
        "GOOGLE_GENAI_CLIENT_MODE",
        "GOOGLE_GENAI_REPLAYS_DIRECTORY",
        "GOOGLE_GENAI_REPLAY_ID",
    ):
        monkeypatch.delenv(name, raising=False)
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
    echoes: tuple[tuple[dict[str, object], ...], ...] = (
        (
            {
                "type": "thought",
                "signature": "sig",
                "summary": [{"type": "text", "text": "plan"}],
            },
            {"type": "model_output", "content": [{"type": "text", "text": "Checking."}]},
            {"type": "function_call", "id": "list", "name": "list_dir", "arguments": {}},
            {"type": "function_call", "id": "bad", "name": "read_file", "arguments": {}},
        ),
    )
    data = format_request(WorkerContext("Check policy.", specs, (history,)), echoes=echoes)
    bodies: list[bytes] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        bodies.append(request.content)
        return httpx2.Response(200, json=response())

    with interactions_client(
        api_key="invalid-test-placeholder", timeout=1, transport=httpx2.MockTransport(handle)
    ) as client:
        raw = client.interactions.create(
            model=MODEL,
            input=data.input,
            tools=data.tools,
            store=False,
            generation_config={"max_output_tokens": 20},
        )
        assert isinstance(raw, Interaction)
    (body,) = bodies
    payload = json.loads(body)
    assert payload["store"] is False
    assert payload["tools"] == [
        {
            "type": "function",
            "name": s["name"],
            "description": s["description"],
            "parameters": s["parameters"],
        }
        for s in specs
    ]
    prompt, thought, assistant, first_call, second_call, first_result, second_result = payload[
        "input"
    ]
    assert prompt == {
        "type": "user_input",
        "content": [{"type": "text", "text": "Check policy."}],
    }
    assert thought["signature"] == "sig"
    assert assistant["content"] == [{"type": "text", "text": "Checking."}]
    assert first_call == {
        "type": "function_call",
        "id": "list",
        "name": "list_dir",
        "arguments": {},
    }
    assert second_call["id"] == "bad"
    assert first_result == {
        "type": "function_result",
        "call_id": "list",
        "name": "list_dir",
        "result": [{"type": "text", "text": '{"entries":["policy.txt"]}\n2 calls left'}],
    }
    assert second_result["is_error"] is True
    assert second_result["result"][0]["text"].endswith("1 call left")
    reply = parse_reply(raw, expected_model=MODEL)
    assert reply.content.tool_calls == (REPORT,)
    assert reply.content.stop_reason == "tool_use"
    assert reply.usage == TokenUsage(uncached_input=5, output=3)


def test_hidden_budget_and_tool_only_history() -> None:
    exchange = Exchange("", (LIST,), (ToolReply("list", {"entries": []}),))
    echoes: tuple[tuple[dict[str, object], ...], ...] = (
        ({"type": "function_call", "id": "list", "name": "list_dir", "arguments": {}},),
    )
    data = format_request(WorkerContext("List.", (), (exchange,)), echoes=echoes)
    assert data.input[1] == {
        "type": "function_call",
        "id": "list",
        "name": "list_dir",
        "arguments": {},
    }
    assert data.input[2] == {
        "type": "function_result",
        "call_id": "list",
        "name": "list_dir",
        "result": [{"type": "text", "text": '{"entries":[]}'}],
    }


def test_mismatched_history_rejected() -> None:
    exchange = Exchange("", (LIST,), (ToolReply("wrong", {}),))
    echoes: tuple[tuple[dict[str, object], ...], ...] = (
        ({"type": "function_call", "id": "list", "name": "list_dir", "arguments": {}},),
    )
    with pytest.raises(ValueError, match="ordered"):
        format_request(WorkerContext("List.", (), (exchange,)), echoes=echoes)


def test_missing_echoes_rejected() -> None:
    exchange = Exchange("", (LIST,), (ToolReply("list", {}),))
    with pytest.raises(ValueError, match="echoed"):
        format_request(WorkerContext("List.", (), (exchange,)))


def test_visible_text_reasoning_and_cached_usage() -> None:
    raw = Interaction.model_validate(
        response(
            status="requires_action",
            steps=cast(
                list[object],
                [
                    {
                        "type": "thought",
                        "signature": "sig",
                        "summary": [{"type": "text", "text": "Provider summary"}],
                    },
                    {
                        "type": "model_output",
                        "content": [
                            {"type": "text", "text": "One "},
                            {"type": "text", "text": "two"},
                        ],
                    },
                    {
                        "type": "function_call",
                        "id": "list",
                        "name": "list_dir",
                        "arguments": {},
                    },
                    CALL,
                ],
            ),
            usage={
                "total_input_tokens": 12,
                "total_output_tokens": 3,
                "total_thought_tokens": 4,
                "total_cached_tokens": 7,
                "total_tokens": 19,
            },
        )
    )
    reply = parse_reply(raw, expected_model=MODEL)
    assert reply.content.text == "One two"
    assert reply.content.reasoning == "Provider summary"
    assert reply.content.tool_calls == (LIST, REPORT)
    assert reply.usage == TokenUsage(uncached_input=5, output=7, cache_read=7)
    echoed = echo_steps(raw)
    assert echoed[0]["signature"] == "sig"


def test_completed_text_does_not_dispatch(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path)
    raw = Interaction.model_validate(
        response(
            status="completed",
            steps=[{"type": "model_output", "content": [{"type": "text", "text": "Done."}]}],
        )
    )
    turn = run_worker_turn(
        gateway, tools, BOUNDS, lambda model, timeout: parse_reply(raw, expected_model=model)
    )
    assert not turn.results and not tools.finished
    (entry,) = tools.log.read_entries()
    assert isinstance(entry, ModelTurn)
    content = tools.log.read_content(entry)
    assert content.stop_reason == "end_turn" and content.tool_calls == ()
    assert entry.charged_tokens == 8


def test_incomplete_stop_does_not_dispatch(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path)
    raw = Interaction.model_validate(response(status="incomplete", steps=[CALL]))
    turn = run_worker_turn(
        gateway, tools, BOUNDS, lambda model, timeout: parse_reply(raw, expected_model=model)
    )
    assert not turn.results and not tools.finished
    (entry,) = tools.log.read_entries()
    assert isinstance(entry, ModelTurn)
    content = tools.log.read_content(entry)
    assert content.stop_reason == "max_tokens" and content.tool_calls == ()
    assert entry.charged_tokens == 8


def test_completed_tool_use_can_dispatch(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path)
    raw = Interaction.model_validate(response(status="completed"))
    turn = run_worker_turn(
        gateway, tools, BOUNDS, lambda model, timeout: parse_reply(raw, expected_model=model)
    )
    assert turn.submitted and tools.finished
    assert turn.results[0].result == {"status": "submitted"}


@pytest.mark.parametrize(
    "changes",
    [
        {"model": "other"},
        {"status": "failed"},
        {"status": "requires_action", "steps": []},
        {
            "status": "completed",
            "steps": [
                {
                    "type": "model_output",
                    "content": [{"type": "image", "data": "abc", "mime_type": "image/png"}],
                }
            ],
        },
        {
            "status": "requires_action",
            "steps": [
                {
                    "type": "google_search_call",
                    "id": "search",
                    "arguments": {"queries": ["acme"]},
                }
            ],
        },
        {"usage": USAGE | {"total_input_tokens": -1, "total_tokens": 2}},
        {"usage": USAGE | {"total_tokens": 15}},
        {"usage": USAGE | {"total_cached_tokens": 9}},
        {"usage": USAGE | {"total_tool_use_tokens": 9}},
        {"usage": USAGE | {"total_audio_seconds": 2}},
        {"usage": USAGE | {"grounding_tool_count": [{"type": "google_search", "count": 1}]}},
        {"service_tier": "priority"},
        {"errors": [{"message": "failed"}]},
        {"output_image": {"type": "image", "data": "abc", "mime_type": "image/png"}},
    ],
)
def test_unsupported_response_rejected(changes: dict[str, object]) -> None:
    raw = Interaction.model_validate(response(**changes))
    with pytest.raises(ValueError):
        parse_reply(raw, expected_model=MODEL)


ERROR: dict[str, object] = {"error": {"code": 14, "message": "LEAKME"}}
NO_DETAILS: dict[str, object] = {"error": {}}
TEXT: dict[str, object] = {"type": "text", "text": "Done."}
OUTPUT: dict[str, object] = {"type": "model_output", "content": [TEXT]}
THOUGHT: dict[str, object] = {"type": "thought", "signature": "sig", "summary": [TEXT]}


@pytest.mark.parametrize("status", ["requires_action", "completed", "incomplete"])
@pytest.mark.parametrize(
    "changes",
    [
        ERROR,
        {"errors": [{"message": "LEAKME"}]},
        {"steps": [CALL | ERROR]},
        {"steps": [CALL | NO_DETAILS]},
        {"steps": [CALL | {"errors": [ERROR]}]},
        {"steps": [CALL | {"is_error": True}]},
        {"steps": [CALL, CALL | {"id": "second"} | ERROR]},
        {"steps": [THOUGHT | ERROR, CALL]},
        {"steps": [OUTPUT | ERROR, CALL]},
        {"steps": [THOUGHT | {"summary": [TEXT | ERROR]}, CALL]},
        {"steps": [OUTPUT | {"content": [TEXT | ERROR]}, CALL]},
    ],
)
def test_an_error_anywhere_in_a_reply_is_a_failure(changes: dict[str, object], status: str) -> None:
    raw = Interaction.model_validate(response(**(changes | {"status": status})))
    with pytest.raises(ValueError, match="unexpected Gemini error in a reply") as caught:
        parse_reply(raw, expected_model=MODEL)
    assert "LEAKME" not in "".join(traceback.format_exception(caught.value))


def test_an_empty_error_field_or_an_argument_named_error_is_accepted() -> None:
    call = CALL | {"arguments": {"text": "done"} | ERROR, "error": None, "is_error": False}
    raw = Interaction.model_validate(response(steps=[call], error=None, errors=[]))
    reply = parse_reply(raw, expected_model=MODEL)
    assert reply.content.stop_reason == "tool_use"
    assert reply.content.tool_calls[0].args == {"text": "done"} | ERROR


def test_missing_usage_cannot_turn_into_zero_cost() -> None:
    raw = Interaction.model_validate(response()).model_copy(update={"usage": None})
    with pytest.raises(ValueError, match="missing token usage"):
        parse_reply(raw, expected_model=MODEL)


def test_missing_usage_counts_cannot_turn_into_zero_cost() -> None:
    raw = Interaction.model_validate(response(usage={}))
    with pytest.raises(ValueError, match="missing token usage"):
        parse_reply(raw, expected_model=MODEL)


def test_invalid_response_does_not_echo_provider_payload() -> None:
    raw = Interaction.model_validate(response()).model_copy(
        update={
            "usage": {
                "total_input_tokens": "LEAKME",
                "total_output_tokens": 3,
                "total_tokens": 8,
            }
        }
    )
    with pytest.raises(ValueError, match="invalid Gemini response") as caught:
        parse_reply(raw, expected_model=MODEL)
    formatted = "".join(traceback.format_exception(caught.value))
    assert "LEAKME" not in str(caught.value)
    assert caught.value.__suppress_context__ is True
    assert "LEAKME" not in formatted
