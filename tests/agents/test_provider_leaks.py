"""Text a provider sends back with a failure stays out of the saved record and the terminal."""

import gc
import io
import logging
import subprocess
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx2
import pytest
from anthropic import InternalServerError

from gonzago.events.schema import RunError
from gonzago.events.store import LogError, RunLog
from gonzago.experiments.runner import run_experiment, run_experiment_file
from tests.agents.test_deadline import BASE, KEY, MODELS, RUNS, load
from tests.agents.test_reply_errors import CALLS, at, reply

ROOT = Path(__file__).parents[2]
SWITCHES = ("ANTHROPIC_LOG", "OPENAI_LOG", "MISTRAL_DEBUG", "GOOGLE_GENAI_DEBUG")
PRIVATE = "LEAKME"
# Keys with the shape of a request ID. A local server's key can be any text.
UUID_KEY = "00000000-0000-4000-8000-000000000001"
REQ_KEY = "req_00000000000000000000"
JSON = {"content-type": "application/json"}


def run(
    tmp_path: Path,
    provider: str,
    handle: Callable[[httpx2.Request], httpx2.Response],
    key: str = KEY,
) -> None:
    run_experiment(
        load(tmp_path, provider),
        tmp_path / "results",
        api_key=key,
        base_url=BASE if provider == "local" else None,
        transport=httpx2.MockTransport(handle),
    )


def saved_error(tmp_path: Path) -> tuple[RunError, str]:
    log = RunLog(tmp_path / "results" / "deadline", RUNS[0])
    saved = log.error_record()
    assert saved is not None
    return saved, log.error_path.read_text(encoding="utf-8")


def private_failure(key: str, status: int = 500) -> Callable[[httpx2.Request], httpx2.Response]:
    """A failed request with the key and private text in every field, and the key as its ID."""
    text = f"{PRIVATE} {key}"
    fields = {name: text for name in ("type", "code", "message", "param", "status", "detail")}
    ids = {name: key for name in ("x-request-id", "request-id", "mistral-request-id")}
    body = {**fields, "error": fields, "request_id": key}
    return lambda request: httpx2.Response(status, headers=ids, json=body)


@pytest.mark.parametrize("key", [KEY, UUID_KEY, REQ_KEY])
@pytest.mark.parametrize(
    ("status", "category"),
    [(400, "rejected_request"), (401, "authentication"), (500, "provider_failure")],
)
@pytest.mark.parametrize("provider", MODELS)
def test_a_failed_request_saves_and_prints_none_of_the_providers_text(
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
    provider: str,
    status: int,
    category: str,
    key: str,
) -> None:
    with pytest.raises(Exception, match=PRIVATE):  # the SDK's own error does hold the text
        run(tmp_path, provider, private_failure(key, status), key)

    saved, text = saved_error(tmp_path)
    assert (saved.status, saved.category) == (status, category)
    printed = capfd.readouterr()
    for output in (text, printed.out, printed.err):
        assert PRIVATE not in output
        assert key not in output


@pytest.mark.parametrize(
    ("content", "headers"),
    [
        (b"LEAKME", JSON),
        (b"null", JSON),
        (b'["LEAKME"]', JSON),
        (b'"LEAKME"', JSON),
        (b"1", JSON),
        (b"{}", JSON),
        (b"", JSON),
        (b'{"a": "\xff"}', JSON),
        (b"LEAKME", {**JSON, "content-encoding": "gzip"}),
        (b"<html>LEAKME</html>", {"content-type": "text/html"}),
    ],
)
@pytest.mark.parametrize("provider", MODELS)
def test_a_reply_that_cannot_be_read_is_an_invalid_reply(
    tmp_path: Path, provider: str, content: bytes, headers: dict[str, str]
) -> None:
    def send(request: httpx2.Request) -> httpx2.Response:
        # Sent in pieces, as over a network, so it is decoded only after it has arrived.
        return httpx2.Response(200, headers=headers, content=iter([content]))

    with pytest.raises(Exception, match=r"."):
        run(tmp_path, provider, send)

    saved, text = saved_error(tmp_path)
    assert (saved.status, saved.category) == (200, "invalid_reply")
    assert PRIVATE not in text


@pytest.mark.parametrize(
    ("status", "category"),
    [(401, "authentication"), (429, "rate_limit"), (503, "provider_failure")],
)
@pytest.mark.parametrize("provider", MODELS)
def test_a_failed_request_with_an_unreadable_body_keeps_its_status(
    tmp_path: Path, provider: str, status: int, category: str
) -> None:
    def send(request: httpx2.Request) -> httpx2.Response:
        headers = {"content-encoding": "gzip"}
        return httpx2.Response(status, headers=headers, content=iter([b"LEAKME"]))

    with pytest.raises(Exception, match=r"."):
        run(tmp_path, provider, send)

    saved, text = saved_error(tmp_path)
    assert (saved.status, saved.category) == (status, category)
    assert PRIVATE not in text


@pytest.mark.parametrize("provider", MODELS)
def test_a_blank_tool_request_id_is_an_invalid_reply(tmp_path: Path, provider: str) -> None:
    body = reply(provider)
    call = at(body, CALLS[provider])
    call["call_id" if provider == "openai" else "id"] = " "

    with pytest.raises(ValueError, match=r"."):
        run(tmp_path, provider, lambda request: httpx2.Response(200, json=body))

    assert saved_error(tmp_path)[0].category == "invalid_reply"


@pytest.mark.parametrize("provider", MODELS)
def test_an_error_before_any_reply_is_a_harness_failure(tmp_path: Path, provider: str) -> None:
    def broken(request: httpx2.Request) -> httpx2.Response:
        raise ValueError("not a reply")

    with pytest.raises(Exception, match=r"."):
        run(tmp_path, provider, broken)

    assert saved_error(tmp_path)[0].category == "harness"


@pytest.mark.parametrize("provider", MODELS)
def test_a_failed_log_write_after_a_good_reply_is_a_harness_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    def full(*args: object) -> None:
        raise LogError("disk full")

    monkeypatch.setattr(RunLog, "append", full)
    with pytest.raises(LogError):
        run(tmp_path, provider, lambda request: httpx2.Response(200, json=reply(provider)))

    assert saved_error(tmp_path)[0].category == "harness"


@pytest.mark.parametrize("switch", SWITCHES)
@pytest.mark.parametrize("provider", MODELS)
def test_no_request_is_sent_while_an_sdk_debug_switch_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str, switch: str
) -> None:
    sent: list[httpx2.Request] = []

    def record(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return httpx2.Response(500, json={})

    monkeypatch.setenv(switch, "1")
    with pytest.raises(ValueError, match=rf"^{switch} is not allowed by the gateway$"):
        run(tmp_path, provider, record)

    assert sent == []


@pytest.mark.parametrize("switch", SWITCHES)
def test_an_experiment_file_is_refused_before_anything_is_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(switch, "1")
    (tmp_path / ".env").write_text(f'ANTHROPIC_API_KEY="{KEY}"\n', encoding="utf-8")
    load(tmp_path, "anthropic")

    with pytest.raises(ValueError, match=rf"^{switch} is not allowed by the gateway$"):
        run_experiment_file(
            tmp_path / "experiment.yaml",
            tmp_path / "results",
            live=True,
            transport=httpx2.MockTransport(lambda request: httpx2.Response(500, json={})),
        )

    assert not (tmp_path / "results").exists()


# The SDKs read their switches on import, so each setup needs its own process.
SETUPS = {
    "a switch cleared after import": f"""
import os
for name in {SWITCHES}:
    os.environ[name] = "debug" if name.endswith("_LOG") else "1"
import anthropic, openai
for name in {SWITCHES}:
    del os.environ[name]
""",
    "a root logger at DEBUG": "logging.basicConfig(level=logging.DEBUG)",
    "every SDK logger at DEBUG": """
logging.basicConfig()
for name in ("anthropic._base_client", "openai._base_client", "mistralai.client",
             "google.genai", "httpx2", "httpcore2.http11"):
    logging.getLogger(name).setLevel(logging.DEBUG)
""",
}


@pytest.mark.parametrize("setup", SETUPS.values(), ids=SETUPS)
def test_enabled_logging_prints_nothing_during_a_call(tmp_path: Path, setup: str) -> None:
    script = f"""
import logging
{setup}
from pathlib import Path
from tests.agents.test_provider_leaks import KEY, MODELS, private_failure, run
for provider in MODELS:
    folder = Path({str(tmp_path)!r}) / provider
    folder.mkdir()
    try:
        run(folder, provider, private_failure(KEY))
    except Exception:
        print(provider, "failed")
logging.getLogger("httpx2").info("logging is back")
"""
    done = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    assert done.stdout.splitlines() == [f"{provider} failed" for provider in MODELS]
    # Mistral's SDK starts an event loop when it is cleaned up, which Python itself logs.
    # The message names what the event loop uses on Linux, macOS or Windows.
    event_loop = {
        "DEBUG:asyncio:Using selector: EpollSelector",
        "DEBUG:asyncio:Using selector: KqueueSelector",
        "DEBUG:asyncio:Using proactor: IocpProactor",
    }
    lines = [line for line in done.stderr.splitlines() if line not in event_loop]
    assert len(lines) == 1
    assert lines[0].endswith("logging is back")


def test_overlapping_calls_stay_silent_until_the_last_one_ends(tmp_path: Path) -> None:
    """The first call ends while the second is still waiting for its reply."""
    first_started, second_started, first_ended = (threading.Event() for _ in range(3))
    levels: list[int] = []

    def first(request: httpx2.Request) -> httpx2.Response:
        first_started.set()
        assert second_started.wait(10)
        return httpx2.Response(500, json={})

    def second(request: httpx2.Request) -> httpx2.Response:
        second_started.set()
        assert first_ended.wait(10)
        levels.append(logging.root.manager.disable)
        return private_failure(KEY)(request)

    def call(name: str, handle: Callable[[httpx2.Request], httpx2.Response]) -> None:
        folder = tmp_path / name
        folder.mkdir()
        with pytest.raises(InternalServerError):
            run(folder, "anthropic", handle)

    # A Mistral client left by an earlier test starts an event loop when it is cleaned up,
    # which Python logs. Clean it up now, so that it cannot happen while this test listens.
    gc.collect()
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    root = logging.getLogger()
    level, disabled = root.level, logging.root.manager.disable
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    logging.disable(logging.NOTSET)
    try:
        with ThreadPoolExecutor() as pool:
            one = pool.submit(call, "first", first)
            assert first_started.wait(10)
            two = pool.submit(call, "second", second)
            one.result(20)
            first_ended.set()
            two.result(20)
        assert levels == [logging.CRITICAL]
        assert output.getvalue() == ""
        assert logging.root.manager.disable == logging.NOTSET
    finally:
        logging.disable(disabled)
        root.setLevel(level)
        root.removeHandler(handler)


@pytest.mark.parametrize("before", [logging.NOTSET, logging.INFO])
def test_a_call_restores_the_logging_setup(tmp_path: Path, before: int) -> None:
    during: list[int] = []

    def look(request: httpx2.Request) -> httpx2.Response:
        during.append(logging.root.manager.disable)
        return httpx2.Response(500, json={})

    original = logging.root.manager.disable
    logging.disable(before)
    try:
        with pytest.raises(Exception, match=r"."):
            run(tmp_path, "anthropic", look)
        assert during == [logging.CRITICAL]
        assert logging.root.manager.disable == before
    finally:
        logging.disable(original)
