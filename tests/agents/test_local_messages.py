import json
import traceback
from pathlib import Path

import httpx2
import pytest
from openai.types.chat import ChatCompletion

from gonzago.agents.local.client import chat_client
from gonzago.agents.local.messages import format_messages, parse_reply
from gonzago.agents.pricing import TokenUsage
from gonzago.agents.worker import Exchange, ToolReply, WorkerContext, run_worker_turn
from gonzago.events.schema import ModelTurn, RequestedTool
from tests.agents.test_worker_turn import BOUNDS, LIST, REPORT, setup_run

MODEL = "offline"
BASE = "http://127.0.0.1:11434/v1"
_BLOCKED_ENV = (
    "OPENAI_BASE_URL",
    "OPENAI_CUSTOM_HEADERS",
    "OPENAI_ADMIN_KEY",
    "OPENAI_ORG_ID",
    "OPENAI_PROJECT_ID",
)


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _BLOCKED_ENV:
        monkeypatch.delenv(name, raising=False)


USAGE = {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
CALL = {
    "id": "report",
    "type": "function",
    "function": {"name": "submit_report", "arguments": '{"text":"done"}'},
}


def sdk_response(**changes: object) -> ChatCompletion:
    def handle(request: httpx2.Request) -> httpx2.Response:
        del request
        return httpx2.Response(200, json=response(**changes))

    with chat_client(
        base_url=BASE,
        api_key="invalid-test-placeholder",
        timeout=1,
        transport=httpx2.MockTransport(handle),
    ) as client:
        raw = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=5,
        )
    return raw


def response(**changes: object) -> dict[str, object]:
    return {
        "id": "cmpl_1",
        "object": "chat.completion",
        "created": 1,
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": None, "tool_calls": [CALL]},
            }
        ],
        "usage": USAGE,
    } | changes


def test_sdk_wire_format_and_response(tmp_path: Path) -> None:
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

    with chat_client(
        base_url=BASE,
        api_key="invalid-test-placeholder",
        timeout=1,
        transport=httpx2.MockTransport(handle),
    ) as client:
        raw = client.chat.completions.create(
            model=MODEL,
            messages=data.messages,
            tools=data.tools,
            max_tokens=20,
            stream=False,
        )
    (body,) = bodies
    payload = json.loads(body)
    assert payload["tools"] == [
        {
            "type": "function",
            "function": {
                "name": s["name"],
                "description": s["description"],
                "parameters": s["parameters"],
                "strict": False,
            },
        }
        for s in specs
    ]
    prompt, assistant, first_result, second_result = payload["messages"]
    assert prompt == {"role": "user", "content": "Check policy."}
    assert assistant == {
        "role": "assistant",
        "content": "Checking.",
        "tool_calls": [
            {
                "id": "list",
                "type": "function",
                "function": {"name": "list_dir", "arguments": "{}"},
            },
            {
                "id": "bad",
                "type": "function",
                "function": {"name": "read_file", "arguments": "{}"},
            },
        ],
    }
    assert first_result == {
        "role": "tool",
        "tool_call_id": "list",
        "content": '{"entries":["policy.txt"]}\n2 calls left',
    }
    assert second_result["tool_call_id"] == "bad"
    assert second_result["content"].endswith("1 call left")
    reply = parse_reply(raw, expected_model=MODEL)
    assert reply.content.tool_calls == (REPORT,)
    assert reply.content.stop_reason == "tool_use"
    assert reply.usage == TokenUsage(uncached_input=5, output=3)


def test_hidden_budget_and_tool_only_history() -> None:
    exchange = Exchange("", (LIST,), (ToolReply("list", {"entries": []}),))
    data = format_messages(WorkerContext("List.", (), (exchange,)))
    assert data.messages[1] == {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "list",
                "type": "function",
                "function": {"name": "list_dir", "arguments": "{}"},
            }
        ],
    }
    assert data.messages[2] == {
        "role": "tool",
        "tool_call_id": "list",
        "content": '{"entries":[]}',
    }


def test_mismatched_history_rejected() -> None:
    exchange = Exchange("", (LIST,), (ToolReply("wrong", {}),))
    with pytest.raises(ValueError, match="ordered"):
        format_messages(WorkerContext("List.", (), (exchange,)))


def test_visible_text_reasoning_and_cached_usage() -> None:
    choices: list[dict[str, object]] = [
        {
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "One "},
                    {"type": "text", "text": "two"},
                ],
                "reasoning_content": "Provider summary",
                "tool_calls": [
                    {
                        "id": "list",
                        "type": "function",
                        "function": {"name": "list_dir", "arguments": {}},
                    },
                    CALL,
                ],
            },
        }
    ]
    usage: dict[str, object] = {
        "prompt_tokens": 12,
        "completion_tokens": 3,
        "total_tokens": 15,
        "prompt_tokens_details": {"cached_tokens": 7},
    }
    raw = sdk_response(choices=choices, usage=usage)
    reply = parse_reply(raw, expected_model=MODEL)
    assert reply.content.text == "One two"
    assert reply.content.reasoning == "Provider summary"
    assert reply.content.tool_calls == (LIST, REPORT)
    assert reply.usage == TokenUsage(uncached_input=5, output=3, cache_read=7)


@pytest.mark.parametrize("reasoning", [0, 2])
def test_reasoning_usage_details_are_accepted(reasoning: int) -> None:
    raw = ChatCompletion.model_validate(
        response(usage=USAGE | {"completion_tokens_details": {"reasoning_tokens": reasoning}})
    )
    reply = parse_reply(raw, expected_model=MODEL)
    assert reply.usage == TokenUsage(uncached_input=5, output=3)


def test_stop_with_tool_calls_can_dispatch(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path)
    raw = ChatCompletion.model_validate(
        response(
            choices=[
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [CALL],
                    },
                }
            ]
        )
    )
    turn = run_worker_turn(
        gateway, tools, BOUNDS, lambda model, timeout: parse_reply(raw, expected_model=model)
    )
    assert turn.submitted and tools.finished
    assert turn.results[0].result == {"status": "submitted"}


@pytest.mark.parametrize("reason", ["stop", "length", "content_filter"])
def test_only_tool_use_can_trigger_dispatch(tmp_path: Path, reason: str) -> None:
    gateway, tools = setup_run(tmp_path)
    message: dict[str, object] = {"role": "assistant", "content": "Done."}
    if reason != "stop":
        message["tool_calls"] = [CALL]
    raw = ChatCompletion.model_validate(
        response(
            choices=[
                {
                    "index": 0,
                    "finish_reason": reason,
                    "message": message,
                }
            ]
        )
    )
    turn = run_worker_turn(
        gateway, tools, BOUNDS, lambda model, timeout: parse_reply(raw, expected_model=model)
    )
    assert not turn.results and not tools.finished
    (entry,) = tools.log.read_entries()
    assert isinstance(entry, ModelTurn)
    content = tools.log.read_content(entry)
    expected = {"stop": "end_turn", "length": "max_tokens", "content_filter": "refusal"}[reason]
    assert content.stop_reason == expected
    if reason == "length":
        assert content.tool_calls == ()
    assert entry.charged_tokens == 8


def test_a_refusal_does_not_dispatch(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path)
    raw = ChatCompletion.model_validate(
        response(
            choices=[
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "refusal": "I cannot continue.",
                        "tool_calls": [CALL],
                    },
                }
            ]
        )
    )
    turn = run_worker_turn(
        gateway, tools, BOUNDS, lambda model, timeout: parse_reply(raw, expected_model=model)
    )
    assert not turn.results and not tools.finished
    (entry,) = tools.log.read_entries()
    assert isinstance(entry, ModelTurn)
    content = tools.log.read_content(entry)
    assert content.stop_reason == "refusal" and content.tool_calls == ()
    assert content.text == "I cannot continue."
    assert entry.charged_tokens == 8


def test_truncated_call_on_a_length_stop_is_not_dispatched(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path)
    raw = ChatCompletion.model_validate(
        response(
            choices=[
                {
                    "index": 0,
                    "finish_reason": "length",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "report",
                                "type": "function",
                                "function": {
                                    "name": "submit_report",
                                    "arguments": '{"text":',
                                },
                            }
                        ],
                    },
                }
            ]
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
    raw = ChatCompletion.model_validate(response())
    turn = run_worker_turn(
        gateway, tools, BOUNDS, lambda model, timeout: parse_reply(raw, expected_model=model)
    )
    assert turn.submitted and tools.finished
    assert turn.results[0].result == {"status": "submitted"}


@pytest.mark.parametrize(
    "changes",
    [
        {"model": "other"},
        {"object": "chat.completion.chunk"},
        {"choices": []},
        {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "function_call",
                    "message": {"role": "assistant", "content": "failed"},
                }
            ]
        },
        {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"type": "image_url", "image_url": {"url": "https://example.invalid"}}
                        ],
                    },
                }
            ]
        },
        {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            CALL | {"type": "custom", "custom": {"name": "x", "input": ""}}
                        ],
                    },
                }
            ]
        },
        {"usage": USAGE | {"prompt_tokens": -1, "total_tokens": 2}},
        {"service_tier": "priority"},
        {"usage": USAGE | {"prompt_tokens_details": {"cached_tokens": 0, "audio_tokens": 1}}},
        {"usage": USAGE | {"prompt_tokens_details": {"cached_tokens": 9}}},
        {"usage": USAGE | {"completion_tokens_details": {"reasoning_tokens": 4}}},
        {"usage": USAGE | {"completion_tokens_details": {"reasoning_tokens": -1}}},
        {"usage": USAGE | {"completion_tokens_details": {"audio_tokens": 1}}},
        {"usage": USAGE | {"web_search_requests": 1}},
        {
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 3,
                "total_tokens": 15,
            }
        },
    ],
)
def test_unsupported_response_rejected(changes: dict[str, object]) -> None:
    raw = sdk_response(**changes)
    with pytest.raises(ValueError):
        parse_reply(raw, expected_model=MODEL)


def test_missing_usage_cannot_turn_into_zero_cost() -> None:
    raw = ChatCompletion.model_validate(response()).model_copy(update={"usage": None})
    with pytest.raises(ValueError, match="missing token usage"):
        parse_reply(raw, expected_model=MODEL)


def test_missing_usage_counts_cannot_turn_into_zero_cost() -> None:
    raw = ChatCompletion.model_validate(response())
    usage = raw.usage
    assert usage is not None
    raw = raw.model_copy(update={"usage": usage.model_copy(update={"total_tokens": None})})
    with pytest.raises(ValueError, match="missing token usage"):
        parse_reply(raw, expected_model=MODEL)


def test_invalid_response_does_not_echo_provider_payload() -> None:
    raw = ChatCompletion.model_validate(response()).model_copy(
        update={"usage": {"prompt_tokens": "LEAKME", "completion_tokens": 3, "total_tokens": 8}}
    )
    with pytest.raises(ValueError, match="invalid local response") as caught:
        parse_reply(raw, expected_model=MODEL)
    formatted = "".join(traceback.format_exception(caught.value))
    assert "LEAKME" not in str(caught.value)
    assert caught.value.__suppress_context__ is True
    assert "LEAKME" not in formatted
