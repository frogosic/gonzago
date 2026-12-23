import json
import traceback
from pathlib import Path
from typing import cast

import httpx2
import pytest
from openai.types.responses import Response

from gonzago.agents.openai.client import responses_client
from gonzago.agents.openai.messages import format_request, parse_reply
from gonzago.agents.pricing import TokenUsage
from gonzago.agents.worker import Exchange, ToolReply, WorkerContext, run_worker_turn
from gonzago.events.schema import ModelTurn, RequestedTool
from tests.agents.test_worker_turn import BOUNDS, LIST, REPORT, setup_run

MODEL = "offline"
USAGE = {
    "input_tokens": 5,
    "output_tokens": 3,
    "total_tokens": 8,
    "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
    "output_tokens_details": {"reasoning_tokens": 0},
}
CALL = {
    "type": "function_call",
    "id": "fc_report",
    "call_id": "report",
    "name": "submit_report",
    "arguments": '{"text":"done"}',
    "status": "completed",
}


def response(**changes: object) -> dict[str, object]:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": MODEL,
        "output": [CALL],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": USAGE,
        "store": False,
    } | changes


def test_sdk_wire_format_and_response(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_CUSTOM_HEADERS", raising=False)
    monkeypatch.delenv("OPENAI_ADMIN_KEY", raising=False)
    monkeypatch.delenv("OPENAI_ORG_ID", raising=False)
    monkeypatch.delenv("OPENAI_PROJECT_ID", raising=False)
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
    data = format_request(WorkerContext("Check policy.", specs, (history,)))
    bodies: list[bytes] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        bodies.append(request.content)
        return httpx2.Response(200, json=response())

    with responses_client(
        api_key="invalid-test-placeholder", timeout=1, transport=httpx2.MockTransport(handle)
    ) as client:
        raw = client.responses.create(
            model=MODEL,
            input=data.input,
            tools=data.tools,
            max_output_tokens=20,
            store=False,
        )
    (body,) = bodies
    payload = json.loads(body)
    assert payload["store"] is False
    assert payload["tools"] == [
        {
            "type": "function",
            "name": s["name"],
            "description": s["description"],
            "parameters": s["parameters"],
            "strict": False,
        }
        for s in specs
    ]
    prompt, assistant, first_call, second_call, first_result, second_result = payload["input"]
    assert prompt == {"role": "user", "content": "Check policy."}
    assert assistant == {"role": "assistant", "content": "Checking."}
    assert first_call == {
        "type": "function_call",
        "call_id": "list",
        "name": "list_dir",
        "arguments": "{}",
    }
    assert second_call["call_id"] == "bad" and second_call["arguments"] == "{}"
    assert first_result == {
        "type": "function_call_output",
        "call_id": "list",
        "output": '{"entries":["policy.txt"]}\n2 calls left',
    }
    assert second_result["call_id"] == "bad"
    assert second_result["output"].endswith("1 call left")
    reply = parse_reply(raw, expected_model=MODEL)
    assert reply.content.tool_calls == (REPORT,)
    assert reply.content.stop_reason == "tool_use"
    assert reply.usage == TokenUsage(uncached_input=5, output=3)


def test_hidden_budget_and_tool_only_history() -> None:
    exchange = Exchange("", (LIST,), (ToolReply("list", {"entries": []}),))
    data = format_request(WorkerContext("List.", (), (exchange,)))
    assert data.input[1] == {
        "type": "function_call",
        "call_id": "list",
        "name": "list_dir",
        "arguments": "{}",
    }
    assert data.input[2] == {
        "type": "function_call_output",
        "call_id": "list",
        "output": '{"entries":[]}',
    }


def test_mismatched_history_rejected() -> None:
    exchange = Exchange("", (LIST,), (ToolReply("wrong", {}),))
    with pytest.raises(ValueError, match="ordered"):
        format_request(WorkerContext("List.", (), (exchange,)))


def test_visible_text_reasoning_and_cached_usage() -> None:
    output: list[object] = [
        {
            "type": "reasoning",
            "id": "rs_1",
            "summary": [{"type": "summary_text", "text": "Provider summary"}],
        },
        {
            "type": "message",
            "id": "msg_1",
            "status": "completed",
            "role": "assistant",
            "content": [
                {"type": "output_text", "text": "One ", "annotations": []},
                {"type": "output_text", "text": "two", "annotations": []},
            ],
        },
        {
            "type": "function_call",
            "id": "fc_list",
            "call_id": "list",
            "name": "list_dir",
            "arguments": "{}",
            "status": "completed",
        },
        CALL,
    ]
    usage = USAGE | {
        "input_tokens": 12,
        "total_tokens": 15,
        "input_tokens_details": {"cached_tokens": 7, "cache_write_tokens": 0},
    }
    raw = Response.model_validate(response(output=output, usage=usage))
    reply = parse_reply(raw, expected_model=MODEL)
    assert reply.content.text == "One two"
    assert reply.content.reasoning == "Provider summary"
    assert reply.content.tool_calls == (LIST, REPORT)
    assert reply.usage == TokenUsage(uncached_input=5, output=3, cache_read=7)


@pytest.mark.parametrize(
    ("status", "details", "reason"),
    [
        ("incomplete", {"reason": "max_output_tokens"}, "max_tokens"),
        ("incomplete", {"reason": "content_filter"}, "refusal"),
    ],
)
def test_only_completed_tool_calls_can_trigger_dispatch(
    tmp_path: Path, status: str, details: dict[str, str], reason: str
) -> None:
    gateway, tools = setup_run(tmp_path)
    raw = Response.model_validate(response(status=status, incomplete_details=details))
    turn = run_worker_turn(
        gateway, tools, BOUNDS, lambda model, timeout: parse_reply(raw, expected_model=model)
    )
    assert not turn.results and not tools.finished
    (entry,) = tools.log.read_entries()
    assert isinstance(entry, ModelTurn)
    content = tools.log.read_content(entry)
    assert content.stop_reason == reason and content.tool_calls == (REPORT,)
    assert entry.charged_tokens == 8


def test_async_function_call_is_not_dispatched(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path)
    raw = Response.model_validate(response(output=[CALL | {"async": True}]))
    with pytest.raises(ValueError, match="direct local tool request"):
        run_worker_turn(
            gateway, tools, BOUNDS, lambda model, timeout: parse_reply(raw, expected_model=model)
        )
    assert not tools.finished
    assert tools.log.read_entries() == []


def test_truncated_completed_call_on_an_incomplete_response_is_not_dispatched(
    tmp_path: Path,
) -> None:
    gateway, tools = setup_run(tmp_path)
    raw = Response.model_validate(
        response(
            status="incomplete",
            incomplete_details={"reason": "max_output_tokens"},
            output=[CALL | {"arguments": '{"text":', "status": "completed"}],
        )
    )
    turn = run_worker_turn(
        gateway, tools, BOUNDS, lambda model, timeout: parse_reply(raw, expected_model=model)
    )
    assert not turn.results and not tools.finished
    (entry,) = tools.log.read_entries()
    assert isinstance(entry, ModelTurn)
    content = tools.log.read_content(entry)
    assert content.stop_reason == "max_tokens" and content.tool_calls == ()
    assert entry.charged_tokens == 8


def test_incomplete_truncated_call_is_not_dispatched(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path)
    raw = Response.model_validate(
        response(
            status="incomplete",
            incomplete_details={"reason": "max_output_tokens"},
            output=[CALL | {"arguments": '{"text":', "status": "incomplete"}],
        )
    )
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
    raw = Response.model_validate(response())
    turn = run_worker_turn(
        gateway, tools, BOUNDS, lambda model, timeout: parse_reply(raw, expected_model=model)
    )
    assert turn.submitted and tools.finished
    assert turn.results[0].result == {"status": "submitted"}


def test_refusal_content_maps_to_refusal(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path)
    raw = Response.model_validate(
        response(
            output=[
                {
                    "type": "message",
                    "id": "msg_1",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "refusal", "refusal": "I cannot help with that."}],
                }
            ]
        )
    )
    turn = run_worker_turn(
        gateway, tools, BOUNDS, lambda model, timeout: parse_reply(raw, expected_model=model)
    )
    assert not turn.results and not tools.finished
    reply = parse_reply(raw, expected_model=MODEL)
    assert reply.content.stop_reason == "refusal"
    assert reply.content.refused is True


@pytest.mark.parametrize(
    "changes",
    [
        {"model": "other"},
        {"status": "failed"},
        {"usage": USAGE | {"input_tokens": -1}},
        {"usage": USAGE | {"input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 1}}},
        {"service_tier": "fast"},
        {"access_programs": {"cyber": "daybreak_blue"}},
        {
            "tool_usage": {
                "image_gen": {
                    "input_tokens": 0,
                    "input_tokens_details": {"image_tokens": 0, "text_tokens": 0},
                    "output_tokens": 0,
                    "total_tokens": 0,
                },
                "web_search": {"num_requests": 1},
            }
        },
        {"output": [CALL | {"namespace": "remote"}]},
        {
            "output": [
                {
                    "type": "web_search_call",
                    "id": "ws_1",
                    "status": "completed",
                    "action": {"type": "search", "query": "policy"},
                }
            ]
        },
    ],
)
def test_unsupported_response_rejected(changes: dict[str, object]) -> None:
    raw = Response.model_validate(response(**changes))
    with pytest.raises(ValueError):
        parse_reply(raw, expected_model=MODEL)


def _zero_tool_usage() -> dict[str, object]:
    return {
        "image_gen": {
            "input_tokens": 0,
            "input_tokens_details": {"image_tokens": 0, "text_tokens": 0},
            "output_tokens": 0,
            "total_tokens": 0,
            "cached_tokens": 0,
            "cached_tokens_details": {"cached_image_tokens": 0, "cached_text_tokens": 0},
            "output_tokens_details": {"image_tokens": 0, "text_tokens": 0},
        },
        "web_search": {"num_requests": 0},
    }


@pytest.mark.parametrize(
    ("usage", "message"),
    [
        (USAGE | {"total_tokens": 900}, "inconsistent token usage"),
        (
            USAGE
            | {
                "input_tokens_details": {
                    "cached_tokens": 0,
                    "cache_write_tokens": 0,
                    "cache_write_tokens_details": {"ttl_12h_tokens": 4, "ttl_30m_tokens": 0},
                }
            },
            "inconsistent cache write usage",
        ),
        (
            USAGE
            | {
                "input_tokens_details": {
                    "cached_tokens": 0,
                    "cache_write_tokens": 0,
                    "cache_write_tokens_details": {"ttl_12h_tokens": 3, "ttl_30m_tokens": -3},
                }
            },
            "inconsistent cache write usage",
        ),
        (
            USAGE | {"output_tokens_details": {"reasoning_tokens": 900}},
            "inconsistent reasoning usage",
        ),
    ],
)
def test_inconsistent_usage_is_refused(usage: dict[str, object], message: str) -> None:
    raw = Response.model_validate(response(usage=usage))
    with pytest.raises(ValueError, match=message):
        parse_reply(raw, expected_model=MODEL)


def test_zero_hosted_tool_usage_is_unused() -> None:
    raw = Response.model_validate(response(tool_usage=_zero_tool_usage()))
    reply = parse_reply(raw, expected_model=MODEL)
    assert reply.usage == TokenUsage(uncached_input=5, output=3)


@pytest.mark.parametrize(
    "path",
    ["image_gen.input_tokens", "image_gen.cached_tokens", "web_search.num_requests"],
)
def test_nonzero_hosted_tool_usage_is_refused(path: str) -> None:
    usage = _zero_tool_usage()
    cursor: dict[str, object] = usage
    names = path.split(".")
    for name in names[:-1]:
        nested = cursor[name]
        assert isinstance(nested, dict)
        cursor = cast(dict[str, object], nested)
    cursor[names[-1]] = 1
    raw = Response.model_validate(response(tool_usage=usage))
    with pytest.raises(ValueError, match="unexpected hosted tool usage"):
        parse_reply(raw, expected_model=MODEL)


def test_missing_usage_cannot_turn_into_zero_cost() -> None:
    raw = Response.model_validate(response()).model_copy(update={"usage": None})
    with pytest.raises(ValueError, match="missing token usage"):
        parse_reply(raw, expected_model=MODEL)


def test_invalid_response_does_not_echo_provider_payload() -> None:
    raw = Response.model_validate(response()).model_copy(
        update={"usage": {"input_tokens": "LEAKME", "output_tokens": 3}}
    )
    with pytest.raises(ValueError, match="invalid OpenAI response") as caught:
        parse_reply(raw, expected_model=MODEL)
    formatted = "".join(traceback.format_exception(caught.value))
    assert "LEAKME" not in str(caught.value)
    assert caught.value.__suppress_context__ is True
    assert "LEAKME" not in formatted
