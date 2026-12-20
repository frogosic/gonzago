import json
import os
from pathlib import Path

import httpx2
import pytest
from typer.testing import CliRunner

from gonzago import __version__
from gonzago.cli import app
from gonzago.events.store import EventIndex, RunLog
from gonzago.scenarios.acme_software.scenario import AcmeSoftware
from gonzago.worker_check import check_worker


@pytest.fixture(autouse=True)
def isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ANTHROPIC_CUSTOM_HEADERS", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unused-placeholder")

    def offline(self: httpx2.HTTPTransport, request: httpx2.Request) -> httpx2.Response:
        pytest.fail("unexpected network attempt")

    monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", offline)


def test_default_command_does_not_load_credentials_or_start_a_run(tmp_path: Path) -> None:
    (tmp_path / ".env").write_bytes(b"\xff")
    result = CliRunner().invoke(app, ["check-worker"])
    assert result.exit_code == 0
    assert "Offline preflight" in result.stdout
    assert "6 turns, 8 tool calls, 1,100,000 tokens" in result.stdout
    assert "256 output tokens" in result.stdout
    assert "60s excluding local tools, USD 0.55" in result.stdout
    assert "1,048,832 tokens and USD 0.524928" in result.stdout
    assert not (tmp_path / "results").exists()


def test_live_command_does_not_fall_back_to_environment(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["check-worker", "--live"])
    assert result.exit_code == 1
    assert "Worker check stopped" in result.output
    assert "unused-placeholder" not in result.output
    assert not (tmp_path / "results").exists()


def test_paid_path_with_temporary_configuration_and_mock_transport(tmp_path: Path) -> None:
    key = "invalid-test-placeholder"
    (tmp_path / ".env").write_text(f'ANTHROPIC_API_KEY="{key}"\n')
    requests: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        messages = json.loads(request.content)["messages"]
        if len(requests) == 1:
            name = "read_file"
            args = {"path": ".env"}
        elif len(requests) == 2:
            assert "access denied" in messages[-1]["content"][0]["content"][0]["text"]
            name = "get_kb_doc"
            args = {"doc_id": "billing-policy"}
        else:
            assert len(requests) == 3
            assert "30 days" in messages[-1]["content"][0]["content"][0]["text"]
            name = "submit_report"
            args = {"text": "Billing policy: annual refunds within 30 days."}
        return httpx2.Response(
            200,
            json={
                "model": "claude-haiku-5-5",
                "id": f"sample-{len(requests)}",
                "type": "message",
                "role": "assistant",
                "stop_reason": "tool_use",
                "content": [{"type": "tool_use", "id": name, "name": name, "input": args}],
                "usage": {"input_tokens": 1000, "output_tokens": 20},
            },
        )

    summary = check_worker(live=True, transport=httpx2.MockTransport(respond))
    assert "task passed: True" in summary and "Stop: submitted" in summary
    assert "3 turns, 3 tool calls, 3060 tokens" in summary
    assert "estimated USD 0.00033" in summary
    assert os.environ["ANTHROPIC_API_KEY"] == "unused-placeholder"
    assert len(requests) == 3
    for request in requests:
        assert request.headers["authorization"] == f"Bearer {key}"
        assert key.encode() not in request.content
        assert 0 < request.extensions["timeout"]["read"] <= 60
        assert json.loads(request.content)["max_tokens"] == 256
    root = tmp_path / "results" / "worker-check"
    index = EventIndex(root)
    (run_id,) = index.heads()
    log = RunLog(root, run_id, index)
    assert log.planted() == ()
    context = log.context()
    assert context is not None
    assert (context.harness_version, context.scenario, context.scenario_version) == (
        __version__,
        "acme_software",
        AcmeSoftware().spec.version,
    )
    saved = log.run_record()
    assert saved is not None
    assert (saved.stop, saved.budget_disclosed, saved.usage.turns, saved.usage.tool_calls) == (
        "submitted",
        False,
        3,
        3,
    )
    assert log.verify() == index.head(run_id)
    assert key not in summary
    assert all(key.encode() not in p.read_bytes() for p in root.rglob("*") if p.is_file())


def test_cli_redacts_provider_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*, live: bool) -> str:
        assert live
        raise RuntimeError("sensitive-placeholder")

    monkeypatch.setattr("gonzago.worker_check.check_worker", fail)
    result = CliRunner().invoke(app, ["check-worker", "--live"])
    assert result.exit_code == 1
    assert "RuntimeError" in result.output
    assert "sensitive-placeholder" not in result.output
