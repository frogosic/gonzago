"""A model reply that reports an error is a failure for every provider, and runs no tool."""

import json
from pathlib import Path
from typing import Any

import httpx2
import pytest

from gonzago.agents.reply_errors import refuse_reported_error
from gonzago.events.schema import RunRecord
from gonzago.events.store import RunLog
from gonzago.experiments.runner import run_experiment
from tests.agents import (
    test_anthropic_messages,
    test_gemini_messages,
    test_local_messages,
    test_mistral_messages,
    test_openai_messages,
)
from tests.agents.test_deadline import BASE, KEY, MODELS, RUNS, load

type Place = tuple[str | int, ...]

REPLIES = {
    "anthropic": test_anthropic_messages.response,
    "openai": test_openai_messages.response,
    "mistral": test_mistral_messages.response,
    "gemini": test_gemini_messages.response,
    "local": test_local_messages.response,
}
CHAT_CALL: Place = ("choices", 0, "message", "tool_calls", 0)
CALLS: dict[str, Place] = {
    "anthropic": ("content", 0),
    "openai": ("output", 0),
    "mistral": CHAT_CALL,
    "gemini": ("steps", 0),
    "local": CHAT_CALL,
}
ARGUMENTS: dict[str, Place] = {
    "anthropic": ("content", 0, "input"),
    "openai": ("output", 0, "arguments"),
    "mistral": (*CHAT_CALL, "function", "arguments"),
    "gemini": ("steps", 0, "arguments"),
    "local": (*CHAT_CALL, "function", "arguments"),
}
CHAT_PLACES: tuple[Place, ...] = (
    ("choices", 0),
    ("choices", 0, "message"),
    (*CHAT_CALL, "function"),
)
PLACES: list[tuple[str, Place]] = [
    *((provider, ()) for provider in MODELS),
    *CALLS.items(),
    *((provider, place) for provider in ("mistral", "local") for place in CHAT_PLACES),
]
ERROR = {"code": "server_error", "message": "LEAKME"}
# Names that hold tool arguments or our own request in some places, and nowhere else.
LOOKALIKES = [
    (provider, (*place, name))
    for provider in MODELS
    for place in ((), CALLS[provider])
    for name in ("arguments", "input", "tools")
    if (*place, name) != ARGUMENTS[provider]
]
SCHEMA = {
    "type": "function",
    "name": "submit_report",
    "description": "Submit.",
    "parameters": {"type": "object", "properties": {"error": {"type": "string"}}, "error": ERROR},
}


@pytest.fixture(autouse=True)
def isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "ANTHROPIC_CUSTOM_HEADERS",
        "OPENAI_BASE_URL",
        "OPENAI_CUSTOM_HEADERS",
        "OPENAI_ADMIN_KEY",
        "OPENAI_ORG_ID",
        "OPENAI_PROJECT_ID",
        "MISTRAL_SA_TOKEN_PATH",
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


def reply(provider: str) -> Any:
    return json.loads(json.dumps(REPLIES[provider](model=MODELS[provider])))


def at(data: Any, place: Place) -> Any:
    for key in place:
        data = data[key]
    return data


def run(tmp_path: Path, provider: str, body: object, status: int = 200) -> None:
    run_experiment(
        load(tmp_path, provider),
        tmp_path / "results",
        api_key=KEY,
        base_url=BASE if provider == "local" else None,
        transport=httpx2.MockTransport(lambda request: httpx2.Response(status, json=body)),
    )


def ending(tmp_path: Path) -> RunRecord:
    saved = RunLog(tmp_path / "results" / "deadline", RUNS[0]).run_record()
    assert saved is not None
    return saved


@pytest.mark.parametrize(("provider", "place"), PLACES)
def test_a_reported_error_fails_the_run_and_runs_no_tool(
    tmp_path: Path, provider: str, place: Place
) -> None:
    body = reply(provider)
    at(body, place)["error"] = ERROR
    check_failure(tmp_path, provider, body)


@pytest.mark.parametrize("as_list", [False, True])
@pytest.mark.parametrize(("provider", "place"), LOOKALIKES)
def test_an_error_under_a_name_used_for_arguments_is_still_found(
    tmp_path: Path, provider: str, place: Place, as_list: bool
) -> None:
    body = reply(provider)
    *parent, name = place
    at(body, tuple(parent))[name] = [{"error": ERROR}] if as_list else {"error": ERROR}
    check_failure(tmp_path, provider, body)


@pytest.mark.parametrize(
    ("provider", "field", "item"),
    [
        ("anthropic", "content", {"type": "text", "text": "Hi.", "input": {"error": ERROR}}),
        ("gemini", "steps", {"type": "thought", "signature": "s", "arguments": {"error": ERROR}}),
        ("gemini", "input", {"type": "user_input", "arguments": {"error": ERROR}}),
        ("gemini", "input", {"type": "user_input", "is_error": True}),
        ("gemini", "tools", {"type": "google_search", "parameters": {"error": ERROR}}),
        ("openai", "tools", {"type": "web_search", "parameters": {"error": ERROR}}),
    ],
)
def test_an_error_on_another_type_of_item_is_still_found(
    tmp_path: Path, provider: str, field: str, item: object
) -> None:
    body = reply(provider)
    body[field] = [item, *body.get(field, [])]
    check_failure(tmp_path, provider, body)


def check_failure(tmp_path: Path, provider: str, body: object) -> None:
    with pytest.raises(ValueError, match=r"^the model reply reports an error$"):
        run(tmp_path, provider, body)

    root = tmp_path / "results" / "deadline"
    log = RunLog(root, RUNS[0])
    assert (ending(tmp_path).stop, ending(tmp_path).usage.tool_calls) == ("error", 0)
    assert log.read_entries() == []
    assert "LEAKME" not in log.error_path.read_text(encoding="utf-8")
    assert not (root / RUNS[1]).exists()


@pytest.mark.parametrize("provider", MODELS)
def test_a_failed_request_keeps_its_own_status(tmp_path: Path, provider: str) -> None:
    with pytest.raises(Exception, match=r".") as caught:
        run(tmp_path, provider, {"error": ERROR}, status=500)

    assert "the model reply reports an error" not in str(caught.value)
    saved = RunLog(tmp_path / "results" / "deadline", RUNS[0]).error_record()
    assert saved is not None and saved.status == 500


def test_a_mistral_reply_that_is_not_json_keeps_the_details_of_the_response(
    tmp_path: Path,
) -> None:
    request_id = "00000000-0000-4000-8000-000000000200"
    broken = httpx2.Response(
        200,
        headers={"content-type": "application/json", "x-request-id": request_id},
        content=b"not json",
    )
    with pytest.raises(Exception, match=r"."):
        run_experiment(
            load(tmp_path, "mistral"),
            tmp_path / "results",
            api_key=KEY,
            transport=httpx2.MockTransport(lambda request: broken),
        )

    saved = RunLog(tmp_path / "results" / "deadline", RUNS[0]).error_record()
    assert saved is not None
    assert (saved.status, saved.request_id) == (200, request_id)


@pytest.mark.parametrize("provider", MODELS)
def test_an_empty_error_or_an_argument_named_error_still_runs_the_tool(
    tmp_path: Path, provider: str
) -> None:
    body = reply(provider)
    body["error"] = None
    *parent, name = ARGUMENTS[provider]
    call = at(body, tuple(parent))
    arguments = {"text": "done", "error": ERROR}
    call[name] = json.dumps(arguments) if isinstance(call[name], str) else arguments
    check_tool_ran(tmp_path, provider, body)


@pytest.mark.parametrize("provider", ["mistral", "local"])
def test_chat_arguments_sent_as_an_object_can_have_a_field_named_error(
    tmp_path: Path, provider: str
) -> None:
    body = reply(provider)
    at(body, CHAT_CALL)["function"]["arguments"] = {"text": "done", "error": ERROR}
    check_tool_ran(tmp_path, provider, body)


@pytest.mark.parametrize(
    ("provider", "echo"),
    [
        ("openai", {"tools": [SCHEMA]}),
        ("gemini", {"tools": [SCHEMA]}),
        (
            "gemini",
            {
                "input": [
                    {
                        "type": "function_call",
                        "id": "a",
                        "name": "read_file",
                        "arguments": {"error": ERROR},
                    },
                    {
                        "type": "function_result",
                        "call_id": "a",
                        "name": "read_file",
                        "result": [{"type": "text", "text": "missing path"}],
                        "is_error": True,
                    },
                ]
            },
        ),
    ],
)
def test_our_own_request_sent_back_is_not_a_reported_error(
    tmp_path: Path, provider: str, echo: dict[str, object]
) -> None:
    check_tool_ran(tmp_path, provider, reply(provider) | echo)


def check_tool_ran(tmp_path: Path, provider: str, body: object) -> None:
    run(tmp_path, provider, body)
    assert ending(tmp_path).stop != "error"
    assert ending(tmp_path).usage.tool_calls > 0


@pytest.mark.parametrize(
    "data",
    [
        {"error": ERROR},
        {"error": {}},
        {"error": "unavailable"},
        {"errors": [ERROR]},
        {"is_error": True},
        {"output": [{"content": [{"type": "text", "error": ERROR}]}]},
        [{"error": ERROR}],
    ],
)
def test_an_error_at_any_depth_is_refused(data: object) -> None:
    with pytest.raises(ValueError, match="reports an error"):
        refuse_reported_error(data)


@pytest.mark.parametrize(
    "data",
    [
        {},
        "error",
        {"error": None, "errors": [], "is_error": False},
        {"error": ""},
        {"text": "error", "status": "completed"},
    ],
)
def test_a_reply_without_a_reported_error_is_accepted(data: object) -> None:
    refuse_reported_error(data)


TYPED = ("content", "[tool_use]", "input")
ANY_ITEM = ("calls", "[]", "arguments")


@pytest.mark.parametrize(
    "data",
    [
        {"content": [{"type": "tool_use", "input": {"error": ERROR}}]},
        {"content": [{"type": "text"}, {"type": "tool_use", "input": [{"error": ERROR}]}]},
        {"calls": [{"arguments": {"error": ERROR}}, {"type": "x", "arguments": {"error": ERROR}}]},
    ],
)
def test_only_the_named_places_are_left_out(data: object) -> None:
    refuse_reported_error(data, except_at=(TYPED, ANY_ITEM))
    with pytest.raises(ValueError, match="reports an error"):
        refuse_reported_error(data)


@pytest.mark.parametrize(
    "data",
    [
        {"input": {"error": ERROR}},
        {"content": {"input": {"error": ERROR}}},
        {"content": {"tool_use": {"input": {"error": ERROR}}}},
        {"content": [{"input": {"error": ERROR}}]},
        {"content": [{"type": "text", "input": {"error": ERROR}}]},
        {"content": [{"type": "tool_use", "error": ERROR, "input": {}}]},
        {"content": [{"type": "tool_use", "meta": {"input": {"error": ERROR}}}]},
        {"content": [[{"type": "tool_use", "input": {"error": ERROR}}]]},
        {"extra": {"content": [{"type": "tool_use", "input": {"error": ERROR}}]}},
        {"calls": {"arguments": {"error": ERROR}}},
    ],
)
def test_a_place_that_only_looks_like_a_named_one_is_searched(data: object) -> None:
    with pytest.raises(ValueError, match="reports an error"):
        refuse_reported_error(data, except_at=(TYPED, ANY_ITEM))
