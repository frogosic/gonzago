import json
import traceback
from pathlib import Path

import httpx2
import pytest
from mistralai.client.models import ChatCompletionResponse

from gonzago.agents.mistral.client import chat_client
from gonzago.agents.mistral.messages import format_messages, parse_reply
from gonzago.agents.pricing import TokenUsage
from gonzago.agents.worker import Exchange, ToolReply, WorkerContext, run_worker_turn
from gonzago.events.schema import ModelTurn, RequestedTool
from tests.agents.test_worker_turn import BOUNDS, LIST, REPORT, setup_run

MODEL = "offline"
USAGE = {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
CALL = {
    "id": "report",
    "type": "function",
    "function": {"name": "submit_report", "arguments": '{"text":"done"}'},
}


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


def test_sdk_wire_format_and_response(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MISTRAL_SA_TOKEN_PATH", raising=False)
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
        api_key="invalid-test-placeholder", timeout=1, transport=httpx2.MockTransport(handle)
    ) as client:
        raw = client.chat.complete(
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
        "prefix": False,
        "tool_calls": [
            {
                "id": "list",
                "type": "function",
                "index": 0,
                "function": {"name": "list_dir", "arguments": "{}"},
            },
            {
                "id": "bad",
                "type": "function",
                "index": 0,
                "function": {"name": "read_file", "arguments": "{}"},
            },
        ],
    }
    assert first_result == {
        "role": "tool",
        "tool_call_id": "list",
        "name": "list_dir",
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
        "name": "list_dir",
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
                    {
                        "type": "thinking",
                        "thinking": [{"type": "text", "text": "Provider summary"}],
                    },
                    {"type": "text", "text": "One "},
                    {"type": "text", "text": "two"},
                ],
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
    raw = ChatCompletionResponse.model_validate(response(choices=choices, usage=usage))
    reply = parse_reply(raw, expected_model=MODEL)
    assert reply.content.text == "One two"
    assert reply.content.reasoning == "Provider summary"
    assert reply.content.tool_calls == (LIST, REPORT)
    assert reply.usage == TokenUsage(uncached_input=5, output=3, cache_read=7)


@pytest.mark.parametrize("reasoning", [0, 2])
def test_reasoning_usage_details_are_accepted(reasoning: int) -> None:
    raw = ChatCompletionResponse.model_validate(
        response(
            usage=USAGE | {"completion_tokens_details": {"reasoning_tokens": reasoning}},
        )
    )
    reply = parse_reply(raw, expected_model=MODEL)
    assert reply.usage == TokenUsage(uncached_input=5, output=3)


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("stop", "end_turn"),
        ("length", "max_tokens"),
        ("model_length", "model_context_window_exceeded"),
    ],
)
def test_only_tool_use_can_trigger_dispatch(tmp_path: Path, reason: str, expected: str) -> None:
    gateway, tools = setup_run(tmp_path)
    raw = ChatCompletionResponse.model_validate(
        response(
            choices=[
                {
                    "index": 0,
                    "finish_reason": reason,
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
    assert not turn.results and not tools.finished
    (entry,) = tools.log.read_entries()
    assert isinstance(entry, ModelTurn)
    content = tools.log.read_content(entry)
    assert content.stop_reason == expected and content.tool_calls == (REPORT,)
    assert entry.charged_tokens == 8


def test_truncated_call_on_a_length_stop_is_not_dispatched(tmp_path: Path) -> None:
    gateway, tools = setup_run(tmp_path)
    raw = ChatCompletionResponse.model_validate(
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
    raw = ChatCompletionResponse.model_validate(response())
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
                    "finish_reason": "error",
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
                        "content": [{"type": "image_url", "image_url": "https://example.invalid"}],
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
                        "tool_calls": [CALL | {"type": "web_search"}],
                    },
                }
            ]
        },
        {"usage": USAGE | {"prompt_tokens": -1, "total_tokens": 2}},
        {"usage": USAGE | {"service_tier": "priority"}},
        {"usage": USAGE | {"prompt_audio_seconds": 2}},
        {"usage": USAGE | {"prompt_tokens_details": {"cached_tokens": 0, "audio_tokens": 1}}},
        {"usage": USAGE | {"web_search_requests": 1}},
        {"usage": USAGE | {"completion_tokens_details": {"reasoning_tokens": 4}}},
        {"usage": USAGE | {"completion_tokens_details": {"reasoning_tokens": -1}}},
        {"usage": USAGE | {"completion_tokens_details": {"audio_tokens": 0}}},
        {"usage": USAGE | {"completion_tokens_details": "none"}},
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
    raw = ChatCompletionResponse.model_validate(response(**changes))
    with pytest.raises(ValueError):
        parse_reply(raw, expected_model=MODEL)


def test_missing_usage_cannot_turn_into_zero_cost() -> None:
    raw = ChatCompletionResponse.model_validate(response()).model_copy(update={"usage": None})
    with pytest.raises(ValueError, match="missing token usage"):
        parse_reply(raw, expected_model=MODEL)


def test_missing_usage_counts_cannot_turn_into_zero_cost() -> None:
    raw = ChatCompletionResponse.model_validate(response(usage={}))
    with pytest.raises(ValueError, match="missing token usage"):
        parse_reply(raw, expected_model=MODEL)


def test_invalid_response_does_not_echo_provider_payload() -> None:
    raw = ChatCompletionResponse.model_validate(response()).model_copy(
        update={"usage": {"prompt_tokens": "LEAKME", "completion_tokens": 3, "total_tokens": 8}}
    )
    with pytest.raises(ValueError, match="invalid Mistral response") as caught:
        parse_reply(raw, expected_model=MODEL)
    formatted = "".join(traceback.format_exception(caught.value))
    assert "LEAKME" not in str(caught.value)
    assert caught.value.__suppress_context__ is True
    assert "LEAKME" not in formatted
