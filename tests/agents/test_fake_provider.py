"""A distinct fake provider runs through the offline pipeline without core changes."""

from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path

import httpx2
import pytest
from pydantic import JsonValue
from typer.testing import CliRunner

from gonzago.agents import adapter as adapters
from gonzago.agents.adapter import ModelAdapter, adapter_for
from gonzago.agents.catalogue import ModelPrice, PriceCatalogue
from gonzago.agents.gateway import Reply, RunGateway
from gonzago.agents.pricing import CallBounds, TokenUsage, estimated_input_size
from gonzago.agents.transport import Deadline
from gonzago.agents.worker import (
    PreparedTurn,
    WorkerContext,
    WorkerRun,
    prepare_sized_turn,
    run_model_worker,
)
from gonzago.cli import app
from gonzago.events.schema import ModelContent, RequestedTool
from gonzago.events.store import RunLog
from gonzago.experiments.record import load_plan
from gonzago.experiments.runner import preview_experiment, run_experiment
from gonzago.experiments.spec import ExperimentSpec
from gonzago.grading.regrade import regrade_experiment
from gonzago.grading.view import experiment_cost
from gonzago.sandbox.clock import FakeClock
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.acme_software.scenario import AcmeSoftware
from gonzago.scenarios.base import Task
from tests.agents.test_deadline import KEY, SkippingClock
from tests.grading.test_public_exports import check_recomputed

PROVIDER = "fake"
MODEL = "fake-worker"
CEILING = 100_000
MAX_OUTPUT = 256
INPUT_RATE = Decimal(1)
OUTPUT_RATE = Decimal(2)
TURN_USAGE = TokenUsage(uncached_input=100, output=20)
TURN_COST = (INPUT_RATE * 100 + OUTPUT_RATE * 20) / 1_000_000
RESERVED_TOKENS = CEILING + MAX_OUTPUT
RESERVED_COST = (INPUT_RATE * CEILING + OUTPUT_RATE * MAX_OUTPUT) / 1_000_000

PRICING = f"""\
unit: USD_per_million_tokens
models:
  - provider: {PROVIDER}
    model: {MODEL}
    source: https://example.invalid/pricing
    checked: 2026-12-27
    input_ceiling: {CEILING}
    max_output: {MAX_OUTPUT}
    rates:
      standard:
        uncached_input: {INPUT_RATE}
        output: {OUTPUT_RATE}
"""

EXPERIMENT = f"""\
id: fake_usage
scenario: acme_software
provider: {PROVIDER}
model: {MODEL}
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
      max_output_tokens: {MAX_OUTPUT}
"""


class FakeAdapter:
    """In-process worker backend. It never loads an SDK or opens a network connection."""

    provider: str = PROVIDER
    recognises_too_long: bool = False

    def __init__(self, clock: SkippingClock | None = None) -> None:
        self._clock = clock

    def request_settings(self) -> dict[str, JsonValue]:
        return {"stream": False}

    def bounds(self, model: ModelPrice, *, max_output_tokens: int) -> CallBounds:
        if model.provider != PROVIDER or model.source == "self-hosted":
            raise ValueError("expected direct fake pricing")
        ceiling, maximum = model.input_ceiling, model.max_output
        if ceiling is None or maximum is None:
            raise ValueError("a model card needs an input ceiling and a maximum output")
        if type(max_output_tokens) is not int or not 1 <= max_output_tokens <= maximum:
            raise ValueError(f"max_output_tokens must be an integer from 1 to {maximum}")
        rates = model.rates.standard
        if not rates.uncached_input or not rates.output:
            raise ValueError("positive input and output rates are required")
        return CallBounds(
            max_prompt_tokens=ceiling,
            max_output_tokens=max_output_tokens,
            cache_categories=frozenset(),
        )

    def request_bound(self, context: WorkerContext) -> int:
        request = _format(context)
        return estimated_input_size(
            request, items=1 + len(context.history), tools=len(context.tools)
        )

    def load_key(self) -> str:
        return KEY

    def load_base_url(self) -> str | None:
        return None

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
        del transport
        if base_url is not None:
            raise ValueError("this provider does not use a base URL")
        if not api_key:
            raise ValueError("an explicit fake API key is required")
        bounds = self.bounds(gateway.model, max_output_tokens=max_output_tokens)

        def prepare(context: WorkerContext) -> PreparedTurn:
            request = _format(context)

            def send(model: str, deadline: Deadline) -> Reply:
                del model
                remaining = deadline.left()
                if self._clock is not None:
                    self._clock.skipped += remaining
                    raise httpx2.ReadTimeout(
                        "no reply",
                        request=httpx2.Request("POST", "https://fake.invalid/"),
                    )
                return _reply(context)

            return prepare_sized_turn(
                bounds,
                lambda: estimated_input_size(
                    request, items=1 + len(context.history), tools=len(context.tools)
                ),
                send,
            )

        return run_model_worker(task, gateway, tools, prepare, disclose_budget=disclose_budget)


def _format(context: WorkerContext) -> dict[str, object]:
    history: list[dict[str, object]] = []
    for exchange in context.history:
        history.append(
            {
                "text": exchange.text,
                "requests": [request.model_dump() for request in exchange.requests],
                "results": [reply.result for reply in exchange.results],
            }
        )
    return {"prompt": context.prompt, "tools": list(context.tools), "history": history}


def _reply(context: WorkerContext) -> Reply:
    if not context.history:
        content = ModelContent(
            text="",
            reasoning=None,
            tool_calls=(
                RequestedTool(
                    call_id="lookup",
                    name="call_mcp_tool",
                    args={"name": "list_invoices", "args": {"month": "2026-11"}},
                ),
            ),
            stop_reason="tool_use",
        )
        return Reply(content, TURN_USAGE)
    total = _unpaid_total(context.history[-1].results[0].result)
    content = ModelContent(
        text="",
        reasoning=None,
        tool_calls=(
            RequestedTool(
                call_id="final",
                name="submit_report",
                args={
                    "text": f"Unpaid November invoices total {total} cents.",
                    "answer": {"total_cents": total},
                },
            ),
        ),
        stop_reason="tool_use",
    )
    return Reply(content, TURN_USAGE)


def _unpaid_total(result: Mapping[str, JsonValue]) -> int:
    listed = result["result"]
    assert isinstance(listed, dict)
    rows = listed["invoices"]
    assert isinstance(rows, list)
    total = 0
    for item in rows:
        assert isinstance(item, dict)
        if item["status"] == "unpaid":
            amount = item["amount_cents"]
            assert isinstance(amount, int)
            total += amount
    return total


def _catalogue(tmp_path: Path) -> PriceCatalogue:
    path = tmp_path / "pricing.yaml"
    _ = path.write_text(PRICING, encoding="utf-8")
    return PriceCatalogue.load(path)


def _spec(tmp_path: Path, experiment_id: str) -> ExperimentSpec:
    path = tmp_path / f"{experiment_id}.yaml"
    text = EXPERIMENT.replace("id: fake_usage", f"id: {experiment_id}")
    _ = path.write_text(text, encoding="utf-8")
    spec = ExperimentSpec.load(path)
    assert AcmeSoftware().worker_task(0).id == "unpaid_invoices"
    return spec


def _supply(monkeypatch: pytest.MonkeyPatch, fake: FakeAdapter) -> None:
    production = adapters.adapter_for

    def lookup(provider: str) -> ModelAdapter:
        if provider == PROVIDER:
            return fake
        return production(provider)

    monkeypatch.setattr(adapters, "adapter_for", lookup)


def _pipeline(root: Path) -> None:
    shown = CliRunner().invoke(app, ["show", str(root)])
    graded = CliRunner().invoke(app, ["grade", str(root)])
    reported = CliRunner().invoke(app, ["report", str(root)])
    assert shown.exit_code == 0, shown.output
    assert graded.exit_code == 0, graded.output
    assert reported.exit_code == 0, reported.output
    _ = check_recomputed(root)


def test_production_still_refuses_the_fake_provider(tmp_path: Path) -> None:
    spec = _spec(tmp_path, "fake_usage")
    catalogue = _catalogue(tmp_path)
    with pytest.raises(ValueError, match="unknown provider fake"):
        _ = adapter_for(PROVIDER)
    with pytest.raises(ValueError, match="unknown provider fake"):
        _ = preview_experiment(spec, catalogue)
    with pytest.raises(ValueError, match="unknown provider fake"):
        _ = run_experiment(
            spec,
            tmp_path / "results",
            api_key=KEY,
            catalogue=catalogue,
            clock=FakeClock(),
        )
    assert not (tmp_path / "results").exists()


def test_a_fake_provider_reports_usage_through_the_offline_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeAdapter()
    _supply(monkeypatch, fake)
    spec = _spec(tmp_path, "fake_usage")
    catalogue = _catalogue(tmp_path)

    preview = preview_experiment(spec, catalogue)
    assert f"{PROVIDER}/{MODEL}" in preview
    assert "No bundled card lists this model" in preview

    outcomes = run_experiment(
        spec,
        tmp_path / "results",
        api_key=KEY,
        catalogue=catalogue,
        clock=FakeClock(),
    )
    root = tmp_path / "results" / "fake_usage"
    plan = load_plan(root)
    ending = RunLog(root, "fake_usage-control-worker-0").run_record()

    assert plan.provider == PROVIDER and plan.request_settings == {"stream": False}
    assert len(outcomes) == 1 and outcomes[0].task_succeeded
    assert ending is not None and ending.stop == "submitted"
    assert ending.usage.turns == 2
    assert ending.usage.calls_without_usage == 0
    assert regrade_experiment(root) == outcomes
    cost = experiment_cost(root)
    assert cost.api_usd == TURN_COST * 2
    assert cost.reserved_usd == 0
    _pipeline(root)
    report = (root / "report.json").read_text(encoding="utf-8")
    assert f'"provider": "{PROVIDER}"' in report
    assert '"stop": "submitted"' in (root / "runs.json").read_text(encoding="utf-8")


def test_a_fake_provider_holds_a_reservation_through_the_offline_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = SkippingClock()
    fake = FakeAdapter(clock)
    _supply(monkeypatch, fake)
    spec = _spec(tmp_path, "fake_held")
    catalogue = _catalogue(tmp_path)

    preview = preview_experiment(spec, catalogue)
    assert f"{PROVIDER}/{MODEL}" in preview

    outcomes = run_experiment(
        spec,
        tmp_path / "results",
        api_key=KEY,
        catalogue=catalogue,
        clock=clock,
    )
    root = tmp_path / "results" / "fake_held"
    log = RunLog(root, "fake_held-control-worker-0")
    ending = log.run_record()

    assert len(outcomes) == 1 and not outcomes[0].task_succeeded
    assert ending is not None
    assert (ending.stop, ending.limit_scope, ending.limit_dimension) == (
        "budget",
        "run",
        "wall_time_ms",
    )
    assert (ending.usage.turns, ending.usage.tokens, ending.usage.cost_usd) == (
        1,
        RESERVED_TOKENS,
        RESERVED_COST,
    )
    assert ending.usage.calls_without_usage == 1
    assert log.error_record() is None and log.read_entries() == []
    assert regrade_experiment(root) == outcomes
    cost = experiment_cost(root)
    assert (cost.api_usd, cost.reserved_usd) == (0, RESERVED_COST)
    _pipeline(root)
    assert '"budget"' in (root / "runs.json").read_text(encoding="utf-8")
