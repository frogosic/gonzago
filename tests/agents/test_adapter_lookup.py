"""Preview, execution and replay share one adapter lookup."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import httpx2
import pytest
from pydantic import JsonValue

from gonzago.agents import adapter as adapters
from gonzago.agents.adapter import ModelAdapter, adapter_for
from gonzago.agents.catalogue import ModelPrice
from gonzago.agents.gateway import RunGateway
from gonzago.agents.pricing import CallBounds
from gonzago.agents.worker import WorkerContext, WorkerRun
from gonzago.events.store import RunLog
from gonzago.experiments.record import load_plan
from gonzago.experiments.runner import preview_experiment, run_experiment
from gonzago.experiments.spec import ExperimentSpec
from gonzago.grading.regrade import regrade_experiment
from gonzago.sandbox.clock import FakeClock
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.base import Task
from gonzago.worker_check import check_worker
from tests.agents.test_deadline import KEY, SkippingClock


@pytest.fixture(autouse=True)
def isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "ANTHROPIC_CUSTOM_HEADERS",
        "OPENAI_BASE_URL",
        "OPENAI_CUSTOM_HEADERS",
        "OPENAI_ADMIN_KEY",
        "OPENAI_ORG_ID",
        "OPENAI_PROJECT_ID",
    ):
        monkeypatch.delenv(name, raising=False)


LLM = """\
id: lookup
scenario: acme_software
provider: anthropic
model: claude-haiku-5-5
agent: llm
seeds: [0]
cell_budget:
  tool_calls: 8
  turns: 6
  tokens: 1100000
  cost_usd: "0.55"
arms:
  - name: control
    traps: []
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


class _SuppliedAdapter:
    """A production adapter reached only through the supplied lookup."""

    def __init__(self, inner: ModelAdapter, seen: list[str], *, shift_bounds: bool = False) -> None:
        self._inner = inner
        self._seen = seen
        self._shift_bounds = shift_bounds
        self.provider = inner.provider
        self.recognises_too_long = inner.recognises_too_long

    def request_settings(self) -> dict[str, JsonValue]:
        self._seen.append("request_settings")
        settings = dict(self._inner.request_settings())
        settings["lookup"] = "supplied"
        return settings

    def bounds(self, model: ModelPrice, *, max_output_tokens: int) -> CallBounds:
        self._seen.append("bounds")
        bounds = self._inner.bounds(model, max_output_tokens=max_output_tokens)
        if not self._shift_bounds:
            return bounds
        return bounds.model_copy(update={"max_prompt_tokens": bounds.max_prompt_tokens + 1})

    def request_bound(self, context: WorkerContext) -> int:
        self._seen.append("request_bound")
        return self._inner.request_bound(context)

    def load_key(self) -> str:
        self._seen.append("load_key")
        return self._inner.load_key()

    def load_base_url(self) -> str | None:
        self._seen.append("load_base_url")
        return self._inner.load_base_url()

    def run_worker(
        self,
        task: Task,
        gateway: RunGateway,
        tools: ToolLayer,
        *,
        api_key: str,
        max_output_tokens: int,
        disclose_budget: bool = False,
        transport: httpx2.MockTransport | None = None,
        base_url: str | None = None,
    ) -> WorkerRun:
        self._seen.append("run_worker")
        return self._inner.run_worker(
            task,
            gateway,
            tools,
            api_key=api_key,
            max_output_tokens=max_output_tokens,
            disclose_budget=disclose_budget,
            transport=transport,
            base_url=base_url,
        )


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


def _spec(tmp_path: Path, text: str = LLM) -> ExperimentSpec:
    path = tmp_path / "experiment.yaml"
    _ = path.write_text(text, encoding="utf-8")
    return ExperimentSpec.load(path)


def _invoice_reply(request: httpx2.Request) -> httpx2.Response:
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


def _run(tmp_path: Path) -> Path:
    spec = _spec(tmp_path)
    _ = run_experiment(
        spec,
        tmp_path / "results",
        api_key="invalid-test-placeholder",
        transport=httpx2.MockTransport(_invoice_reply),
        clock=FakeClock(),
    )
    return tmp_path / "results" / "lookup"


def _deadline_run(tmp_path: Path) -> Path:
    spec = _spec(tmp_path, LLM.replace("id: lookup", "id: held"))
    clock = SkippingClock()

    def wait(request: httpx2.Request) -> httpx2.Response:
        clock.skipped += request.extensions["timeout"]["read"]
        raise httpx2.ReadTimeout("no reply", request=request)

    _ = run_experiment(
        spec,
        tmp_path / "held",
        api_key=KEY,
        transport=httpx2.MockTransport(wait),
        clock=clock,
    )
    return tmp_path / "held" / "held"


def _supply(
    monkeypatch: pytest.MonkeyPatch, seen: list[str], *, shift_bounds: bool = False
) -> None:
    production = adapters.adapter_for

    def lookup(provider: str) -> ModelAdapter:
        seen.append(f"lookup:{provider}")
        return _SuppliedAdapter(production(provider), seen, shift_bounds=shift_bounds)

    monkeypatch.setattr(adapters, "adapter_for", lookup)


def test_production_lookup_keeps_the_five_providers_and_refuses_unknown_ids() -> None:
    for provider in ("anthropic", "openai", "mistral", "gemini", "local"):
        assert adapter_for(provider).provider == provider
    with pytest.raises(ValueError, match="unknown provider other"):
        _ = adapter_for("other")


def test_preview_execution_and_replay_use_the_supplied_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []
    _supply(monkeypatch, seen)
    spec = _spec(tmp_path)

    seen.clear()
    preview = preview_experiment(spec)
    assert "anthropic/claude-haiku-5-5" in preview
    assert "lookup:anthropic" in seen
    assert "bounds" in seen and "request_bound" in seen

    seen.clear()
    monkeypatch.chdir(tmp_path)
    summary = check_worker(live=False)
    assert "Offline preflight: anthropic/claude-haiku-5-5" in summary
    assert "lookup:anthropic" in seen
    assert "bounds" in seen and "request_bound" in seen

    seen.clear()
    root = _run(tmp_path)
    plan = load_plan(root)
    assert plan.request_settings["lookup"] == "supplied"
    assert "lookup:anthropic" in seen
    assert "request_settings" in seen and "run_worker" in seen

    seen.clear()
    outcomes = regrade_experiment(root)
    assert len(outcomes) == 1 and outcomes[0].task_succeeded
    assert "lookup:anthropic" in seen and "bounds" in seen


def test_replay_checks_a_held_reservation_through_the_supplied_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _deadline_run(tmp_path)
    outcomes = regrade_experiment(root)
    ending = RunLog(root, "held-control-worker-0").run_record()
    assert len(outcomes) == 1 and ending is not None and ending.stop == "budget"

    seen: list[str] = []
    _supply(monkeypatch, seen, shift_bounds=True)
    with pytest.raises(ValueError, match="does not match"):
        _ = regrade_experiment(root)
    assert "bounds" in seen


def test_a_supplied_lookup_can_refuse_a_production_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _run(tmp_path)
    spec = _spec(tmp_path)

    def refuse(provider: str) -> ModelAdapter:
        raise ValueError(f"supplied lookup refused {provider}")

    monkeypatch.setattr(adapters, "adapter_for", refuse)

    with pytest.raises(ValueError, match="supplied lookup refused anthropic"):
        _ = preview_experiment(spec)
    with pytest.raises(ValueError, match="supplied lookup refused anthropic"):
        _ = check_worker(live=False)
    with pytest.raises(ValueError, match="supplied lookup refused anthropic"):
        _ = run_experiment(
            spec,
            tmp_path / "again",
            api_key="invalid-test-placeholder",
            transport=httpx2.MockTransport(_invoice_reply),
            clock=FakeClock(),
        )
    with pytest.raises(ValueError, match="supplied lookup refused anthropic"):
        _ = regrade_experiment(root)
    assert adapter_for("anthropic").provider == "anthropic"


def test_an_unknown_provider_is_still_refused_without_a_supplied_lookup(tmp_path: Path) -> None:
    spec = _spec(tmp_path, LLM.replace("provider: anthropic", "provider: other"))
    with pytest.raises(ValueError, match="unknown provider other"):
        _ = preview_experiment(spec)
    with pytest.raises(ValueError, match="unknown provider other"):
        _ = run_experiment(spec, tmp_path / "results", api_key="invalid-test-placeholder")
    assert not (tmp_path / "results").exists()
