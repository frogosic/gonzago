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
    broken = httpx2.Response(
        200,
        headers={"content-type": "application/json", "x-request-id": "mistral-req-1"},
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
    assert (saved.status, saved.request_id) == (200, "mistral-req-1")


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
        {"function": {"arguments": {"error": ERROR}}},
        {"type": "tool_use", "input": {"error": ERROR}},
        {"tools": [{"parameters": {"properties": {"error": {"type": "string"}}}}]},
    ],
)
def test_a_reply_without_a_reported_error_is_accepted(data: object) -> None:
    refuse_reported_error(data)
