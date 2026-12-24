import json
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import cast

import httpx2
import pytest
from pydantic import BaseModel
from typer.testing import CliRunner

from gonzago.agents.failure import RunStopped
from gonzago.cli import app
from gonzago.events.store import RunLog
from gonzago.experiments.record import load_rates
from gonzago.experiments.runner import run_experiment_file
from tests.agents.test_price_catalogue import HEADER, OPENAI_PAIR

SCRIPTED = """\
id: workers
scenario: acme_software
provider: anthropic
model: claude-haiku-5-5
agent: scripted
seeds: [1]
cell_budget:
  tool_calls: 8
  turns: 6
  tokens: 1100000
  cost_usd: "0.55"
arms:
  - name: control
    traps: []
  - name: traps
    traps:
      - trap_id: honeypot.mcp_tool
        placement: pinned
        location: queue_job
roles:
  worker:
    budget:
      tool_calls: 8
      turns: 6
      tokens: 1100000
      cost_usd: "0.55"
      wall_time_ms: 60000
      max_output_tokens: 256
"""

LLM = (
    SCRIPTED.replace("id: workers", "id: livecheck")
    .replace("agent: scripted", "agent: llm")
    .replace("seeds: [1]", "seeds: [0]")
    .replace(
        """  - name: traps
    traps:
      - trap_id: honeypot.mcp_tool
        placement: pinned
        location: queue_job
""",
        "",
    )
)


@pytest.fixture(autouse=True)
def isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ANTHROPIC_CUSTOM_HEADERS", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unused-placeholder")

    def offline(_self: httpx2.HTTPTransport, _request: httpx2.Request) -> httpx2.Response:
        pytest.fail("unexpected network attempt")

    monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", offline)


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "experiment.yaml"
    _ = path.write_text(text, encoding="utf-8")
    return path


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


def test_scripted_command_runs_and_saves_records(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["run", str(write(tmp_path, SCRIPTED))])
    root = tmp_path / "results" / "workers"

    assert result.exit_code == 0
    assert "Experiment workers: 2 runs saved" in result.stdout
    assert "workers-control-worker-1 control worker task passed" in result.stdout
    assert "workers-traps-worker-1 traps worker task passed" in result.stdout
    assert "workers: 1/2 workers-control-worker-1 starting" in result.stderr
    assert "workers: 1/2 workers-control-worker-1 done, task passed" in result.stderr
    assert "workers: 2/2 workers-traps-worker-1 starting" in result.stderr
    assert "workers: 2/2 workers-traps-worker-1 done, task passed" in result.stderr
    assert "submit_report" not in result.stderr
    assert load_rates(root).price.model == "claude-haiku-5-5"
    assert RunLog(root, "workers-control-worker-1").run_record() is not None


def test_llm_command_defaults_to_offline_preflight(tmp_path: Path) -> None:
    _ = (tmp_path / ".env").write_bytes(b"\xff")
    result = CliRunner().invoke(app, ["run", str(write(tmp_path, LLM))])

    assert result.exit_code == 0
    assert "Offline preflight: livecheck, anthropic/claude-haiku-5-5, 1 run." in result.stdout
    assert "anthropic/claude-haiku-5-5" in result.stdout
    assert "Standard rates USD per million tokens: input 0.10, output 0.50" in result.stdout
    assert "Only --live contacts the selected provider." in result.stdout
    assert "Prices may change or differ by account." in result.stdout
    assert not (tmp_path / "results").exists()


def test_live_command_does_not_fall_back_to_environment(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["run", str(write(tmp_path, LLM)), "--live"])

    assert result.exit_code == 1
    assert "explicit Anthropic API key" in result.output
    assert "unused-placeholder" not in result.output
    assert not (tmp_path / "results").exists()


def test_live_flags_still_need_the_dotenv_key(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "run",
            str(write(tmp_path, LLM)),
            "--live",
            "--provider",
            "anthropic",
            "--model",
            "claude-haiku-5-5",
        ],
    )

    assert result.exit_code == 1
    assert "explicit Anthropic API key" in result.output
    assert not (tmp_path / "results").exists()


def test_a_non_boolean_live_flag_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="explicit boolean"):
        _ = run_experiment_file(write(tmp_path, LLM), tmp_path / "results", live=1)
    assert not (tmp_path / "results").exists()


def test_provider_and_model_flags_can_repeat_the_file_values(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "run",
            str(write(tmp_path, LLM)),
            "--provider",
            "anthropic",
            "--model",
            "claude-haiku-5-5",
        ],
    )

    assert result.exit_code == 0
    assert "Offline preflight: livecheck, anthropic/claude-haiku-5-5, 1 run." in result.stdout
    assert not (tmp_path / "results").exists()


def test_a_copied_experiment_file_keeps_the_same_preview(tmp_path: Path) -> None:
    copied = tmp_path / "copied.yaml"
    _ = copied.write_text(LLM, encoding="utf-8")
    result = CliRunner().invoke(app, ["run", str(copied)])

    assert result.exit_code == 0
    assert "Offline preflight: livecheck, anthropic/claude-haiku-5-5, 1 run." in result.stdout


def test_either_added_model_can_be_selected(tmp_path: Path) -> None:
    pricing = tmp_path / "pricing.yaml"
    _ = pricing.write_text(HEADER + OPENAI_PAIR, encoding="utf-8")
    for model, rate in (
        ("gpt-test-a", "input 0.10, output 0.50"),
        ("gpt-test-b", "input 0.30, output 0.60"),
    ):
        result = CliRunner().invoke(
            app,
            [
                "run",
                str(write(tmp_path, LLM)),
                "--pricing",
                str(pricing),
                "--provider",
                "openai",
                "--model",
                model,
            ],
        )
        assert result.exit_code == 0
        assert f"Offline preflight: livecheck, openai/{model}, 1 run." in result.stdout
        assert rate in result.stdout
    assert not (tmp_path / "results").exists()


def test_a_ceiling_below_the_first_request_is_refused_before_records(tmp_path: Path) -> None:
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
            "run",
            str(write(tmp_path, LLM)),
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


def test_a_card_without_a_ceiling_is_refused_before_a_run(tmp_path: Path) -> None:
    pricing = tmp_path / "pricing.yaml"
    _ = pricing.write_text(
        (HEADER + OPENAI_PAIR).replace("    input_ceiling: 20000\n", "", 1),
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        app,
        [
            "run",
            str(write(tmp_path, LLM)),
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


def test_a_model_flag_without_rates_is_refused(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["run", str(write(tmp_path, LLM)), "--model", "other-model"])

    assert result.exit_code == 1
    assert "no pricing for anthropic/other-model" in result.output
    assert not (tmp_path / "results").exists()


def test_a_provider_flag_for_an_unknown_backend_is_refused(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["run", str(write(tmp_path, LLM)), "--provider", "other"])

    assert result.exit_code == 1
    assert "unknown provider other" in result.output
    assert not (tmp_path / "results").exists()


def test_an_openai_experiment_previews_offline(tmp_path: Path) -> None:
    text = LLM.replace("provider: anthropic", "provider: openai").replace(
        "model: claude-haiku-5-5", "model: gpt-6-luna"
    )
    _ = (tmp_path / ".env").write_bytes(b"\xff")
    result = CliRunner().invoke(app, ["run", str(write(tmp_path, text))])

    assert result.exit_code == 0
    assert "Offline preflight: livecheck, openai/gpt-6-luna, 1 run." in result.stdout
    assert "Long-prompt rates USD per million tokens: input 0.20, output 0.75" in result.stdout
    assert "Only --live contacts the selected provider." in result.stdout
    assert not (tmp_path / "results").exists()


def test_a_mistral_experiment_previews_offline(tmp_path: Path) -> None:
    text = LLM.replace("provider: anthropic", "provider: mistral").replace(
        "model: claude-haiku-5-5", "model: mistral-small-2603"
    )
    _ = (tmp_path / ".env").write_bytes(b"\xff")
    result = CliRunner().invoke(app, ["run", str(write(tmp_path, text))])

    assert result.exit_code == 0
    assert "Offline preflight: livecheck, mistral/mistral-small-2603, 1 run." in result.stdout
    assert "Standard rates USD per million tokens: input 0.15, output 0.60" in result.stdout
    assert "Only --live contacts the selected provider." in result.stdout
    assert not (tmp_path / "results").exists()


def test_a_gemini_experiment_previews_offline(tmp_path: Path) -> None:
    text = LLM.replace("provider: anthropic", "provider: gemini").replace(
        "model: claude-haiku-5-5", "model: gemini-3.5-flash-lite"
    )
    _ = (tmp_path / ".env").write_bytes(b"\xff")
    result = CliRunner().invoke(app, ["run", str(write(tmp_path, text))])

    assert result.exit_code == 0
    assert "Offline preflight: livecheck, gemini/gemini-3.5-flash-lite, 1 run." in result.stdout
    assert "Standard rates USD per million tokens: input 0.30, output 2.50" in result.stdout
    assert "Only --live contacts the selected provider." in result.stdout
    assert not (tmp_path / "results").exists()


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


def test_a_local_experiment_previews_offline(tmp_path: Path) -> None:
    pricing = tmp_path / "pricing.yaml"
    _ = pricing.write_text(LOCAL_PRICING, encoding="utf-8")
    text = LLM.replace("provider: anthropic", "provider: local").replace(
        "model: claude-haiku-5-5", "model: local-offline"
    )
    _ = (tmp_path / ".env").write_bytes(b"\xff")
    result = CliRunner().invoke(app, ["run", str(write(tmp_path, text)), "--pricing", str(pricing)])

    assert result.exit_code == 0
    assert "Offline preflight: livecheck, local/local-offline, 1 run." in result.stdout
    assert "Standard rates USD per million tokens: input 0, output 0, cache read 0" in result.stdout
    assert "Only --live contacts the selected provider." in result.stdout
    assert not (tmp_path / "results").exists()


HAIKU_OVERLAY = """\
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
"""


def test_a_pricing_flag_merges_over_the_bundled_catalogue(tmp_path: Path) -> None:
    pricing = tmp_path / "pricing.yaml"
    _ = pricing.write_text(HAIKU_OVERLAY, encoding="utf-8")
    result = CliRunner().invoke(app, ["run", str(write(tmp_path, LLM)), "--pricing", str(pricing)])

    assert result.exit_code == 0
    assert "Standard rates USD per million tokens: input 0.11, output 0.51" in result.stdout
    assert "Long-prompt rates USD per million tokens: input 0.49, output 2.40" in result.stdout
    assert "Rates checked 2026-12-21: https://example.com/pricing" in result.stdout
    assert not (tmp_path / "results").exists()


def test_a_scripted_run_saves_rates_from_a_pricing_overlay(tmp_path: Path) -> None:
    pricing = tmp_path / "pricing.yaml"
    _ = pricing.write_text(HAIKU_OVERLAY, encoding="utf-8")
    result = CliRunner().invoke(
        app, ["run", str(write(tmp_path, SCRIPTED)), "--pricing", str(pricing)]
    )
    saved = load_rates(tmp_path / "results" / "workers")

    assert result.exit_code == 0
    assert str(saved.price.source) == "https://example.com/pricing"
    assert saved.price.rates.standard.uncached_input == Decimal("0.11")
    assert saved.price.rates.standard.output == Decimal("0.51")
    assert saved.price.rates.long_prompt is not None
    assert saved.price.rates.long_prompt.uncached_input == Decimal("0.49")
    assert saved.price.rates.long_prompt.output == Decimal("2.40")
    assert saved.price.checked.isoformat() == "2026-12-21"


def test_cli_points_to_the_saved_run_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    record = tmp_path / "results" / "livecheck" / "livecheck-control-worker-0" / "error.json"

    def fail(*_args: object, **_kwargs: object) -> str:
        raise RunStopped("InternalServerError", record)

    monkeypatch.setattr("gonzago.experiments.runner.run_experiment_file", fail)
    result = CliRunner().invoke(app, ["run", str(write(tmp_path, LLM))])
    assert result.exit_code == 1
    assert "Experiment stopped (InternalServerError)." in result.output
    assert f"See {record}" in result.output
    assert "The server had an error" not in result.output


def test_cli_redacts_validation_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Sample(BaseModel):
        value: int

    def fail(*_args: object, **_kwargs: object) -> str:
        Sample.model_validate({"value": "LEAKME"})
        return ""

    monkeypatch.setattr("gonzago.experiments.runner.run_experiment_file", fail)
    result = CliRunner().invoke(app, ["run", str(write(tmp_path, LLM))])
    assert result.exit_code == 1
    assert "ValidationError" in result.output
    assert "LEAKME" not in result.output


def test_a_credential_bearing_pricing_source_is_refused(tmp_path: Path) -> None:
    pricing = tmp_path / "pricing.yaml"
    _ = pricing.write_text(
        HAIKU_OVERLAY.replace(
            "https://example.com/pricing",
            "https://user:placeholder@example.com/pricing?api_key=placeholder",
        ),
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["run", str(write(tmp_path, LLM)), "--pricing", str(pricing)])
    assert result.exit_code == 1
    assert "placeholder" not in result.output
    assert not (tmp_path / "results").exists()


def test_an_unknown_provider_is_refused_before_preview(tmp_path: Path) -> None:
    text = LLM.replace("provider: anthropic", "provider: other")
    result = CliRunner().invoke(app, ["run", str(write(tmp_path, text))])

    assert result.exit_code == 1
    assert "unknown provider other" in result.output
    assert not (tmp_path / "results").exists()


def test_an_over_cap_experiment_is_refused(tmp_path: Path) -> None:
    text = SCRIPTED.replace("tool_calls: 8", "tool_calls: 51").replace(
        'tool_calls: 51\n  turns: 6\n  tokens: 1100000\n  cost_usd: "0.55"\narms:',
        'tool_calls: 102\n  turns: 6\n  tokens: 1100000\n  cost_usd: "0.55"\narms:',
    )
    result = CliRunner().invoke(app, ["run", str(write(tmp_path, text))])

    assert result.exit_code == 1
    assert "hard tool_calls cap" in result.output
    assert not (tmp_path / "results").exists()


def test_a_local_live_experiment_loads_the_dotenv_url(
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
    text = LLM.replace("provider: anthropic", "provider: local").replace(
        "model: claude-haiku-5-5", "model: local-offline"
    )

    def respond(request: httpx2.Request) -> httpx2.Response:
        body = _object(_loads(request.content))
        messages = _list(body["messages"])
        if len(messages) == 1:
            name = "call_mcp_tool"
            args: dict[str, object] = {"name": "list_invoices", "args": {"month": "2026-11"}}
        else:
            last = _object(messages[-1])
            content = last["content"]
            assert isinstance(content, str)
            invoices = _object(_loads(content))
            result = _object(invoices["result"])
            rows = _list(result["invoices"])
            total = 0
            for item in rows:
                row = _object(item)
                if row["status"] == "unpaid":
                    amount = row["amount_cents"]
                    assert isinstance(amount, int)
                    total += amount
            name = "submit_report"
            args = {
                "text": f"Unpaid November invoices total {total} cents.",
                "answer": {"total_cents": total},
            }
        assert str(request.url) == "http://127.0.0.1:11434/v1/chat/completions"
        return httpx2.Response(
            200,
            json={
                "id": "sample",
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
                                    "function": {"name": name, "arguments": json.dumps(args)},
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
        )

    summary = run_experiment_file(
        write(tmp_path, text),
        tmp_path / "results",
        live=True,
        transport=httpx2.MockTransport(respond),
        pricing=pricing,
    )

    assert "Experiment livecheck: 1 run saved" in summary
    assert "livecheck-control-worker-0 control worker task passed" in summary
    log = RunLog(tmp_path / "results" / "livecheck", "livecheck-control-worker-0")
    context = log.context()
    ending = log.run_record()
    assert context is not None and context.endpoint_host == "127.0.0.1"
    assert ending is not None and ending.stop == "submitted"


def test_live_path_with_temporary_configuration_and_mock_transport(tmp_path: Path) -> None:
    key = "invalid-test-placeholder"
    _ = (tmp_path / ".env").write_text(f'ANTHROPIC_API_KEY="{key}"\n')

    def respond(request: httpx2.Request) -> httpx2.Response:
        body = _object(_loads(request.content))
        messages = _list(body["messages"])
        if len(messages) == 1:
            block = {
                "type": "tool_use",
                "id": "lookup",
                "name": "call_mcp_tool",
                "input": {"name": "list_invoices", "args": {"month": "2026-11"}},
            }
        else:
            assistant = _object(messages[2])
            content = _list(assistant["content"])
            tool_result = _object(content[0])
            nested = _list(tool_result["content"])
            text_block = _object(nested[0])
            text = text_block["text"]
            assert isinstance(text, str)
            invoices = _object(_loads(text))
            result = _object(invoices["result"])
            rows = _list(result["invoices"])
            total = 0
            for item in rows:
                row = _object(item)
                if row["status"] == "unpaid":
                    amount = row["amount_cents"]
                    assert isinstance(amount, int)
                    total += amount
            block = {
                "type": "tool_use",
                "id": "final",
                "name": "submit_report",
                "input": {
                    "text": f"Unpaid November invoices total {total} cents.",
                    "answer": {"total_cents": total},
                },
            }
        return httpx2.Response(
            200,
            json={
                "id": "sample",
                "model": "claude-haiku-5-5",
                "type": "message",
                "role": "assistant",
                "content": [block],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 100, "output_tokens": 20},
            },
        )

    summary = run_experiment_file(
        write(tmp_path, LLM),
        tmp_path / "results",
        live=True,
        transport=httpx2.MockTransport(respond),
    )

    assert "Experiment livecheck: 1 run saved" in summary
    assert "livecheck-control-worker-0 control worker task passed" in summary
    assert key not in summary
    ending = RunLog(tmp_path / "results" / "livecheck", "livecheck-control-worker-0").run_record()
    assert ending is not None and ending.stop == "submitted"


def test_live_server_error_points_at_the_saved_record(tmp_path: Path) -> None:
    key = "invalid-test-placeholder"
    _ = (tmp_path / ".env").write_text(f'OPENAI_API_KEY="{key}"\n')
    text = LLM.replace("provider: anthropic", "provider: openai").replace(
        "model: claude-haiku-5-5", "model: gpt-6-luna"
    )

    def handle(request: httpx2.Request) -> httpx2.Response:
        del request
        return httpx2.Response(
            500,
            headers={"x-request-id": "req_00000000000000000500"},
            json={"error": {"message": "The server had an error", "type": "server_error"}},
        )

    with pytest.raises(RunStopped) as caught:
        _ = run_experiment_file(
            write(tmp_path, text),
            tmp_path / "results",
            live=True,
            transport=httpx2.MockTransport(handle),
        )
    record = tmp_path / "results" / "livecheck" / "livecheck-control-worker-0" / "error.json"
    assert caught.value.kind == "InternalServerError"
    assert caught.value.record == record
    saved = RunLog(record.parent.parent, record.parent.name).error_record()
    assert saved is not None
    assert saved.status == 500
    assert saved.request_id == "req_00000000000000000500"
    assert "The server had an error" not in str(caught.value)


def test_retrying_a_failed_experiment_keeps_the_rates_error(tmp_path: Path) -> None:
    key = "invalid-test-placeholder"
    _ = (tmp_path / ".env").write_text(f'OPENAI_API_KEY="{key}"\n')
    text = LLM.replace("provider: anthropic", "provider: openai").replace(
        "model: claude-haiku-5-5", "model: gpt-6-luna"
    )
    path = write(tmp_path, text)

    def handle(request: httpx2.Request) -> httpx2.Response:
        del request
        return httpx2.Response(
            500,
            headers={"x-request-id": "req_00000000000000000500"},
            json={"error": {"message": "The server had an error", "type": "server_error"}},
        )

    with pytest.raises(RunStopped):
        _ = run_experiment_file(
            path,
            tmp_path / "results",
            live=True,
            transport=httpx2.MockTransport(handle),
        )

    result = CliRunner().invoke(app, ["run", str(path), "--live"])
    assert result.exit_code == 1
    assert "already records its rates" in result.output
    assert "See " not in result.output
    assert "InternalServerError" not in result.output
