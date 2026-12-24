"""Text a provider sends back with a failure stays out of the saved record and the terminal."""

from pathlib import Path

import httpx2
import pytest

from gonzago.events.store import RunLog
from gonzago.experiments.runner import run_experiment, run_experiment_file
from tests.agents.test_deadline import BASE, KEY, MODELS, RUNS, load

SWITCHES = ("ANTHROPIC_LOG", "OPENAI_LOG", "MISTRAL_DEBUG", "GOOGLE_GENAI_DEBUG")
PRIVATE = "LEAKME"
TEXT = f"{PRIVATE} {KEY}"
FIELDS = {name: TEXT for name in ("type", "code", "message", "param", "status", "detail")}
HEADERS: dict[str, str] = {
    name: f"{PRIVATE}-{KEY}" for name in ("x-request-id", "request-id", "mistral-request-id")
}


def run(tmp_path: Path, provider: str, transport: httpx2.MockTransport) -> None:
    run_experiment(
        load(tmp_path, provider),
        tmp_path / "results",
        api_key=KEY,
        base_url=BASE if provider == "local" else None,
        transport=transport,
    )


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
) -> None:
    body = {**FIELDS, "error": FIELDS, "request_id": TEXT}

    def fail(request: httpx2.Request) -> httpx2.Response:
        del request
        return httpx2.Response(status, headers=HEADERS, json=body)

    with pytest.raises(Exception, match=PRIVATE):  # the SDK's own error does hold the text
        run(tmp_path, provider, httpx2.MockTransport(fail))

    log = RunLog(tmp_path / "results" / "deadline", RUNS[0])
    saved = log.error_record()
    assert saved is not None
    assert (saved.status, saved.category, saved.request_id) == (status, category, None)
    printed = capfd.readouterr()
    for text in (log.error_path.read_text(encoding="utf-8"), printed.out, printed.err):
        assert PRIVATE not in text
        assert KEY not in text


@pytest.mark.parametrize("provider", MODELS)
def test_a_reply_that_is_not_json_is_an_invalid_reply(tmp_path: Path, provider: str) -> None:
    def garble(request: httpx2.Request) -> httpx2.Response:
        del request
        headers = {"content-type": "application/json"}
        return httpx2.Response(200, headers=headers, content=TEXT.encode())

    with pytest.raises(Exception, match=r"."):
        run(tmp_path, provider, httpx2.MockTransport(garble))

    log = RunLog(tmp_path / "results" / "deadline", RUNS[0])
    saved = log.error_record()
    assert saved is not None and saved.category == "invalid_reply"
    assert PRIVATE not in log.error_path.read_text(encoding="utf-8")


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
        run(tmp_path, provider, httpx2.MockTransport(record))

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
