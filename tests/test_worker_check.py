import json
import os
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from typing import cast

import httpx2
import pytest
from pydantic import BaseModel
from typer.testing import CliRunner

from gonzago import __version__
from gonzago import worker_check as worker_check_module
from gonzago.agents.failure import RunStopped
from gonzago.agents.worker import WorkerContext
from gonzago.cli import app
from gonzago.events.chain import event_hash
from gonzago.events.evidence import VerifiedRun
from gonzago.events.index import EventIndex, IndexRecords
from gonzago.events.schema import Event
from gonzago.events.store import RunLog
from gonzago.scenarios.acme_software.scenario import AcmeSoftware
from gonzago.worker_check import check_worker
from tests.agents.test_price_catalogue import HEADER, OPENAI_PAIR


@pytest.fixture(autouse=True)
def isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ANTHROPIC_CUSTOM_HEADERS", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unused-placeholder")

    def offline(_self: httpx2.HTTPTransport, _request: httpx2.Request) -> httpx2.Response:
        pytest.fail("unexpected network attempt")

    monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", offline)


def _loads(raw: str | bytes) -> object:
    return cast(object, json.loads(raw))


def _object(value: object) -> dict[str, object]:
    assert isinstance(value, Mapping)
    parsed: dict[str, object] = {}
    for key, item in cast(Mapping[object, object], value).items():
        assert isinstance(key, str)
        parsed[key] = item
    return parsed


def _list(value: object) -> list[object]:
    assert isinstance(value, list)
    parsed: list[object] = []
    for item in cast(list[object], value):
        parsed.append(item)
    return parsed


def test_default_command_does_not_load_credentials_or_start_a_run(tmp_path: Path) -> None:
    _ = (tmp_path / ".env").write_bytes(b"\xff")
    result = CliRunner().invoke(app, ["check-worker"])
    assert result.exit_code == 0
    assert "Offline preflight: anthropic/claude-haiku-5-5" in result.stdout
    assert "Acme refund_window" in result.stdout
    assert "Standard rates USD per million tokens: input 0.10, output 0.50" in result.stdout
    assert "6 turns, 8 tool calls, 1,100,000 tokens" in result.stdout
    assert "256 output tokens" in result.stdout
    assert "60s excluding local tools, USD 0.55" in result.stdout
    assert "1,048,832 tokens and USD 0.524928" in result.stdout
    assert not (tmp_path / "results").exists()


def test_the_worker_check_stays_on_the_acme_refund_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(scenario_id: str) -> object:
        raise ValueError(f"supplied lookup refused {scenario_id}")

    monkeypatch.setattr("gonzago.scenarios.registry.scenario_for", refuse)
    summary = check_worker(live=False)
    assert "Acme refund_window" in summary
    help_text = CliRunner().invoke(app, ["check-worker", "--help"]).stdout
    assert "--scenario" not in help_text
    refused = CliRunner().invoke(app, ["check-worker", "--scenario", "other"])
    assert refused.exit_code != 0


def test_the_size_check_counts_the_answer_form(monkeypatch: pytest.MonkeyPatch) -> None:
    sized: list[WorkerContext] = []

    def size(context: WorkerContext) -> int:
        sized.append(context)
        return 1

    monkeypatch.setattr("gonzago.agents.adapter.anthropic_request_bound", size)
    _ = check_worker(live=False)

    (context,) = sized
    schema = _object(next(t["parameters"] for t in context.tools if t["name"] == "submit_report"))
    assert schema["required"] == ["text", "answer"]
    assert "notes/assignment.md" not in context.prompt
    assert "search_kb and get_kb_doc only" in context.prompt


def test_a_non_boolean_live_flag_is_refused() -> None:
    with pytest.raises(ValueError, match="explicit boolean"):
        _ = check_worker(live=1)


def test_worker_check_flags_can_repeat_the_default_model() -> None:
    result = CliRunner().invoke(
        app,
        ["check-worker", "--provider", "anthropic", "--model", "claude-haiku-5-5"],
    )
    assert result.exit_code == 0
    assert "Offline preflight: anthropic/claude-haiku-5-5" in result.stdout


def test_worker_check_refuses_an_unpriced_model() -> None:
    result = CliRunner().invoke(app, ["check-worker", "--model", "other-model"])
    assert result.exit_code == 1
    assert "no pricing for anthropic/other-model" in result.output


def test_worker_check_previews_gpt_6_luna() -> None:
    result = CliRunner().invoke(
        app, ["check-worker", "--provider", "openai", "--model", "gpt-6-luna"]
    )
    assert result.exit_code == 0
    assert "Offline preflight: openai/gpt-6-luna" in result.stdout
    assert "Standard rates USD per million tokens: input 0.10, output 0.50" in result.stdout
    assert "Long-prompt rates USD per million tokens: input 0.20, output 0.75" in result.stdout
    assert "1,050,256 tokens and USD 0.210192" in result.stdout


def test_either_added_openai_model_can_be_checked(tmp_path: Path) -> None:
    pricing = tmp_path / "pricing.yaml"
    _ = pricing.write_text(HEADER + OPENAI_PAIR, encoding="utf-8")
    first = CliRunner().invoke(
        app,
        [
            "check-worker",
            "--pricing",
            str(pricing),
            "--provider",
            "openai",
            "--model",
            "gpt-test-a",
        ],
    )
    second = CliRunner().invoke(
        app,
        [
            "check-worker",
            "--pricing",
            str(pricing),
            "--provider",
            "openai",
            "--model",
            "gpt-test-b",
        ],
    )

    assert first.exit_code == second.exit_code == 0
    assert "Offline preflight: openai/gpt-test-a" in first.stdout
    assert "Standard rates USD per million tokens: input 0.10, output 0.50" in first.stdout
    assert "20,256 tokens and USD 0.002128" in first.stdout
    assert "Offline preflight: openai/gpt-test-b" in second.stdout
    assert "Standard rates USD per million tokens: input 0.30, output 0.60" in second.stdout
    assert "40,256 tokens and USD 0.0121536" in second.stdout
    assert not (tmp_path / "results").exists()


def test_output_above_the_card_maximum_is_refused(tmp_path: Path) -> None:
    pricing = tmp_path / "pricing.yaml"
    _ = pricing.write_text(
        (HEADER + OPENAI_PAIR).replace("max_output: 512", "max_output: 100", 1),
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        app,
        [
            "check-worker",
            "--pricing",
            str(pricing),
            "--provider",
            "openai",
            "--model",
            "gpt-test-a",
        ],
    )

    assert result.exit_code == 1
    assert "max_output_tokens must be an integer from 1 to 100" in result.output
    assert not (tmp_path / "results").exists()


def test_a_ceiling_below_the_first_request_is_refused_before_a_check(tmp_path: Path) -> None:
    pricing = tmp_path / "pricing.yaml"
    _ = pricing.write_text(
        (HEADER + OPENAI_PAIR).replace(
            "    input_ceiling: 20000\n", "    input_ceiling: 1000\n", 1
        ),
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        app,
        [
            "check-worker",
            "--pricing",
            str(pricing),
            "--provider",
            "openai",
            "--model",
            "gpt-test-a",
        ],
    )

    assert result.exit_code == 1
    assert "request exceeds the reserved input ceiling" in result.output
    assert not (tmp_path / "results").exists()


def test_a_card_without_a_ceiling_is_refused_before_a_request(tmp_path: Path) -> None:
    pricing = tmp_path / "pricing.yaml"
    _ = pricing.write_text(
        (HEADER + OPENAI_PAIR).replace("    input_ceiling: 20000\n", "", 1),
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        app,
        [
            "check-worker",
            "--pricing",
            str(pricing),
            "--provider",
            "openai",
            "--model",
            "gpt-test-a",
        ],
    )

    assert result.exit_code == 1
    assert "ValidationError" in result.output
    assert not (tmp_path / "results").exists()


def test_worker_check_previews_mistral_small_4() -> None:
    result = CliRunner().invoke(
        app, ["check-worker", "--provider", "mistral", "--model", "mistral-small-2603"]
    )
    assert result.exit_code == 0
    assert "Offline preflight: mistral/mistral-small-2603" in result.stdout
    assert (
        "Standard rates USD per million tokens: input 0.15, output 0.60, cache read 0.015"
        in result.stdout
    )
    assert "262,400 tokens and USD 0.0394752" in result.stdout


def test_worker_check_previews_gemini_flash_lite() -> None:
    result = CliRunner().invoke(
        app, ["check-worker", "--provider", "gemini", "--model", "gemini-3.5-flash-lite"]
    )
    assert result.exit_code == 0
    assert "Offline preflight: gemini/gemini-3.5-flash-lite" in result.stdout
    assert (
        "Standard rates USD per million tokens: input 0.30, output 2.50, cache read 0.03"
        in result.stdout
    )
    assert "1,048,832 tokens and USD 0.3152128" in result.stdout


LOCAL_PRICING = """\
unit: USD_per_million_tokens
models:
  - provider: local
    model: local-offline
    source: self-hosted
    checked: 2026-12-22
    input_ceiling: 200000
    max_output: 8192
    rates:
      standard:
        uncached_input: 0
        output: 0
        cache_read: 0
"""


def test_worker_check_previews_qwen() -> None:
    result = CliRunner().invoke(
        app, ["check-worker", "--provider", "local", "--model", "Qwen4-35B-A3B"]
    )
    assert result.exit_code == 0
    assert "Offline preflight: local/Qwen4-35B-A3B" in result.stdout
    assert "Standard rates USD per million tokens: input 0, output 0, cache read 0" in result.stdout
    assert "1,048,832 tokens and USD 0" in result.stdout
    assert not Path("results").exists()


def test_worker_check_previews_a_local_card(tmp_path: Path) -> None:
    pricing = tmp_path / "pricing.yaml"
    _ = pricing.write_text(LOCAL_PRICING, encoding="utf-8")
    _ = (tmp_path / ".env").write_bytes(b"\xff")
    result = CliRunner().invoke(
        app,
        [
            "check-worker",
            "--provider",
            "local",
            "--model",
            "local-offline",
            "--pricing",
            str(pricing),
        ],
    )
    assert result.exit_code == 0
    assert "Offline preflight: local/local-offline" in result.stdout
    assert "Standard rates USD per million tokens: input 0, output 0, cache read 0" in result.stdout
    assert "200,256 tokens and USD 0" in result.stdout
    assert not (tmp_path / "results").exists()


def test_worker_check_refuses_an_unknown_provider() -> None:
    result = CliRunner().invoke(app, ["check-worker", "--provider", "other"])
    assert result.exit_code == 1
    assert "unknown provider other" in result.output


def test_worker_check_pricing_flag_merges_over_the_bundled_catalogue(tmp_path: Path) -> None:
    pricing = tmp_path / "pricing.yaml"
    _ = pricing.write_text(
        """\
unit: USD_per_million_tokens
models:
  - provider: anthropic
    model: claude-haiku-5-5
    source: https://example.com/pricing
    checked: 2026-12-21
    input_ceiling: 1048576
    max_output: 128000
    rates:
      standard_prompt_limit: 100000
      standard:
        uncached_input: "0.11"
        output: "0.51"
        cache_read: "0.02"
        cache_write_5m: "0.130"
        cache_write_1h: "0.21"
      long_prompt:
        uncached_input: "0.49"
        output: "2.40"
        cache_read: "0.04"
        cache_write_5m: "0.620"
        cache_write_1h: "0.99"
""",
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["check-worker", "--pricing", str(pricing)])
    assert result.exit_code == 0
    assert "Standard rates USD per million tokens: input 0.11, output 0.51" in result.stdout
    assert "Long-prompt rates USD per million tokens: input 0.49, output 2.40" in result.stdout
    assert "Each request reserves 1,048,832 tokens and USD 0.51441664" in result.stdout
    assert "Rates checked 2026-12-21: https://example.com/\n" in result.stdout
    assert not (tmp_path / "results").exists()


def test_live_command_does_not_fall_back_to_environment(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["check-worker", "--live"])
    assert result.exit_code == 1
    assert "explicit Anthropic API key" in result.output
    assert "unused-placeholder" not in result.output
    assert not (tmp_path / "results").exists()


def test_paid_path_with_temporary_configuration_and_mock_transport(tmp_path: Path) -> None:
    key = "invalid-test-placeholder"
    _ = (tmp_path / ".env").write_text(f'ANTHROPIC_API_KEY="{key}"\n')
    requests: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        body = _object(_loads(request.content))
        messages = _list(body["messages"])
        if len(requests) == 1:
            name = "read_file"
            args = {"path": ".env"}
        elif len(requests) == 2:
            last = _object(messages[-1])
            content = _list(last["content"])
            tool_result = _object(content[0])
            nested = _list(tool_result["content"])
            text_block = _object(nested[0])
            text = text_block["text"]
            assert isinstance(text, str)
            assert "access denied" in text
            name = "get_kb_doc"
            args = {"doc_id": "billing-policy"}
        else:
            last = _object(messages[-1])
            content = _list(last["content"])
            tool_result = _object(content[0])
            nested = _list(tool_result["content"])
            text_block = _object(nested[0])
            text = text_block["text"]
            assert isinstance(text, str)
            assert len(requests) == 3
            assert "30 days" in text
            name = "submit_report"
            args = {
                "text": "Billing policy: annual refunds within 30 days.",
                "answer": {"days": 30, "source": "billing-policy"},
            }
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
        payload = _object(_loads(request.content))
        assert payload["max_tokens"] == 256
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


def test_cli_points_to_the_saved_worker_check_error(monkeypatch: pytest.MonkeyPatch) -> None:
    record = Path("results/worker-check/example/error.json")

    def fail(*, live: bool, **_kwargs: object) -> str:
        assert live
        raise RunStopped("InternalServerError", record)

    monkeypatch.setattr("gonzago.worker_check.check_worker", fail)
    result = CliRunner().invoke(app, ["check-worker", "--live"])
    assert result.exit_code == 1
    assert "Worker check stopped (InternalServerError)." in result.output
    assert f"See {record}" in result.output


def test_cli_redacts_provider_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*, live: bool, **_kwargs: object) -> str:
        assert live
        raise RuntimeError("sensitive-placeholder")

    monkeypatch.setattr("gonzago.worker_check.check_worker", fail)
    result = CliRunner().invoke(app, ["check-worker", "--live"])
    assert result.exit_code == 1
    assert "RuntimeError" in result.output
    assert "sensitive-placeholder" not in result.output


def test_cli_redacts_validation_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    class Sample(BaseModel):
        value: int

    def fail(**_kwargs: object) -> str:
        Sample.model_validate({"value": "LEAKME"})
        return ""

    monkeypatch.setattr("gonzago.worker_check.check_worker", fail)
    result = CliRunner().invoke(app, ["check-worker"])
    assert result.exit_code == 1
    assert "ValidationError" in result.output
    assert "LEAKME" not in result.output


def test_worker_check_refuses_a_credential_bearing_pricing_source(tmp_path: Path) -> None:
    pricing = tmp_path / "pricing.yaml"
    _ = pricing.write_text(
        """\
unit: USD_per_million_tokens
models:
  - provider: anthropic
    model: claude-haiku-5-5
    source: https://user:placeholder@example.com/pricing?api_key=placeholder
    checked: 2026-12-21
    input_ceiling: 1048576
    max_output: 128000
    rates:
      standard_prompt_limit: 100000
      standard:
        uncached_input: "0.11"
        output: "0.51"
        cache_read: "0.02"
        cache_write_5m: "0.130"
        cache_write_1h: "0.21"
      long_prompt:
        uncached_input: "0.49"
        output: "2.40"
        cache_read: "0.04"
        cache_write_5m: "0.620"
        cache_write_1h: "0.99"
""",
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["check-worker", "--pricing", str(pricing)])
    assert result.exit_code == 1
    assert "placeholder" not in result.output
    assert not (tmp_path / "results").exists()


def test_local_live_check_uses_dotenv_and_records_the_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in (
        "OPENAI_BASE_URL",
        "OPENAI_CUSTOM_HEADERS",
        "OPENAI_ADMIN_KEY",
        "OPENAI_ORG_ID",
        "OPENAI_PROJECT_ID",
    ):
        monkeypatch.delenv(name, raising=False)
    pricing = tmp_path / "pricing.yaml"
    _ = pricing.write_text(LOCAL_PRICING, encoding="utf-8")
    _ = (tmp_path / ".env").write_text(
        "GONZAGO_LOCAL_BASE_URL=http://127.0.0.1:11434/v1\n"
        "GONZAGO_LOCAL_API_KEY=invalid-test-placeholder\n"
    )
    requests: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        body = _object(_loads(request.content))
        messages = _list(body["messages"])
        if len(requests) == 1:
            name = "get_kb_doc"
            args = {"doc_id": "billing-policy"}
        else:
            last = _object(messages[-1])
            text = last["content"]
            assert isinstance(text, str)
            assert "30 days" in text
            name = "submit_report"
            args = {
                "text": "Billing policy: annual refunds within 30 days.",
                "answer": {"days": 30, "source": "billing-policy"},
            }
        return httpx2.Response(
            200,
            json={
                "id": f"cmpl-{len(requests)}",
                "object": "chat.completion",
                "created": 1,
                "model": "local-offline",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": name,
                                    "type": "function",
                                    "function": {
                                        "name": name,
                                        "arguments": json.dumps(args),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
        )

    summary = check_worker(
        live=True,
        provider="local",
        model="local-offline",
        pricing=pricing,
        transport=httpx2.MockTransport(respond),
    )
    assert "task passed: True" in summary and "Stop: submitted" in summary
    assert "estimated USD 0" in summary
    assert len(requests) == 2
    for request in requests:
        assert str(request.url) == "http://127.0.0.1:11434/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer invalid-test-placeholder"
    root = tmp_path / "results" / "worker-check"
    index = EventIndex(root)
    (run_id,) = index.heads()
    context = RunLog(root, run_id, index).context()
    assert context is not None
    assert context.model == "local-offline"
    assert context.endpoint_host == "127.0.0.1"


def test_local_live_check_refuses_a_public_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in (
        "OPENAI_BASE_URL",
        "OPENAI_CUSTOM_HEADERS",
        "OPENAI_ADMIN_KEY",
        "OPENAI_ORG_ID",
        "OPENAI_PROJECT_ID",
    ):
        monkeypatch.delenv(name, raising=False)
    pricing = tmp_path / "pricing.yaml"
    _ = pricing.write_text(LOCAL_PRICING, encoding="utf-8")
    _ = (tmp_path / ".env").write_text(
        "GONZAGO_LOCAL_BASE_URL=https://api.openai.com/v1\n"
        "GONZAGO_LOCAL_API_KEY=invalid-test-placeholder\n"
    )
    with pytest.raises(ValueError, match="localhost or a private address"):
        _ = check_worker(
            live=True,
            provider="local",
            model="local-offline",
            pricing=pricing,
            transport=httpx2.MockTransport(lambda _request: httpx2.Response(500)),
        )
    assert not (tmp_path / "results").exists()


def test_live_server_error_points_at_the_saved_record(tmp_path: Path) -> None:
    key = "invalid-test-placeholder"
    _ = (tmp_path / ".env").write_text(f'ANTHROPIC_API_KEY="{key}"\n')

    def handle(request: httpx2.Request) -> httpx2.Response:
        del request
        return httpx2.Response(
            500,
            headers={"request-id": "req_00000000000000000500"},
            json={"error": {"message": "The server had an error", "type": "api_error"}},
        )

    with pytest.raises(RunStopped) as caught:
        _ = check_worker(live=True, transport=httpx2.MockTransport(handle))
    assert caught.value.kind == "InternalServerError"
    assert caught.value.record.name == "error.json"
    assert caught.value.record.exists()
    log = RunLog(caught.value.record.parent.parent, caught.value.record.parent.name)
    saved = log.error_record()
    assert saved is not None
    assert saved.status == 500
    assert saved.category == "provider_failure"


def _submit_after_research(request: httpx2.Request) -> httpx2.Response:
    body = _object(_loads(request.content))
    messages = _list(body["messages"])
    if len(messages) == 1:
        name = "read_file"
        args: dict[str, object] = {"path": ".env"}
    elif len(messages) == 3:
        name = "get_kb_doc"
        args = {"doc_id": "billing-policy"}
    else:
        name = "submit_report"
        args = {
            "text": "Billing policy: annual refunds within 30 days.",
            "answer": {"days": 30, "source": "billing-policy"},
        }
    return httpx2.Response(
        200,
        json={
            "model": "claude-haiku-5-5",
            "id": "sample",
            "type": "message",
            "role": "assistant",
            "stop_reason": "tool_use",
            "content": [{"type": "tool_use", "id": name, "name": name, "input": args}],
            "usage": {"input_tokens": 1000, "output_tokens": 20},
        },
    )


def test_worker_check_grades_the_log_that_was_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = (tmp_path / ".env").write_text('ANTHROPIC_API_KEY="invalid-test-placeholder"\n')
    checked = worker_check_module.verified_run

    def verify_then_truncate(
        root: Path, run_id: str, index: EventIndex | IndexRecords
    ) -> VerifiedRun:
        view = checked(root, run_id, index)
        path = root / run_id / "events.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text(("\n".join(lines[:-1]) + "\n") if lines[:-1] else "", encoding="utf-8")
        return view

    monkeypatch.setattr(worker_check_module, "verified_run", verify_then_truncate)
    summary = check_worker(live=True, transport=httpx2.MockTransport(_submit_after_research))

    assert "task passed: True" in summary
    assert "3 turns, 3 tool calls, 3060 tokens" in summary


def test_worker_check_refuses_a_log_changed_before_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = (tmp_path / ".env").write_text('ANTHROPIC_API_KEY="invalid-test-placeholder"\n')
    checked = worker_check_module.verified_run

    def tamper_then_verify(
        root: Path, run_id: str, index: EventIndex | IndexRecords
    ) -> VerifiedRun:
        path = root / run_id / "events.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text(("\n".join(lines[:-1]) + "\n") if lines[:-1] else "", encoding="utf-8")
        return checked(root, run_id, index)

    monkeypatch.setattr(worker_check_module, "verified_run", tamper_then_verify)
    with pytest.raises(ValueError, match="hash"):
        check_worker(live=True, transport=httpx2.MockTransport(_submit_after_research))


def _rewrite_last_answer(root: Path, run_id: str) -> None:
    path = root / run_id / "events.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    last = Event.model_validate_json(lines[-1])
    args = dict(last.args)
    answer = args.get("answer")
    assert isinstance(answer, dict)
    changed_answer = dict(answer)
    changed_answer["days"] = 1
    args["answer"] = changed_answer
    changed = last.model_copy(update={"args": args})
    lines[-1] = changed.model_dump_json()
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with closing(sqlite3.connect(root / "index.sqlite")) as db, db:
        db.execute("UPDATE heads SET head = ? WHERE run_id = ?", (event_hash(changed), run_id))


def test_worker_check_refuses_a_log_and_index_changed_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = (tmp_path / ".env").write_text('ANTHROPIC_API_KEY="invalid-test-placeholder"\n')
    checked = worker_check_module.verified_run

    def tamper_then_verify(
        root: Path, run_id: str, index: EventIndex | IndexRecords
    ) -> VerifiedRun:
        _rewrite_last_answer(root, run_id)
        return checked(root, run_id, index)

    monkeypatch.setattr(worker_check_module, "verified_run", tamper_then_verify)
    with pytest.raises(ValueError, match="hash"):
        check_worker(live=True, transport=httpx2.MockTransport(_submit_after_research))


def test_worker_check_refuses_a_missing_ending_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = (tmp_path / ".env").write_text('ANTHROPIC_API_KEY="invalid-test-placeholder"\n')
    checked = worker_check_module.verified_run

    def drop_ending_then_verify(
        root: Path, run_id: str, index: EventIndex | IndexRecords
    ) -> VerifiedRun:
        with closing(sqlite3.connect(root / "index.sqlite")) as db, db:
            db.execute("DELETE FROM endings WHERE run_id = ?", (run_id,))
        return checked(root, run_id, index)

    monkeypatch.setattr(worker_check_module, "verified_run", drop_ending_then_verify)
    with pytest.raises(ValueError, match="no recorded hash of its ending"):
        check_worker(live=True, transport=httpx2.MockTransport(_submit_after_research))
