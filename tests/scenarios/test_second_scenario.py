"""A tests-only second scenario runs with a scripted worker and with the fake provider."""

import subprocess
import tarfile
import zipfile
from collections.abc import Mapping
from pathlib import Path

import httpx2
import pytest
from pydantic import JsonValue
from typer.testing import CliRunner

from gonzago.agents import adapter as adapters
from gonzago.agents.adapter import ModelAdapter, adapter_for
from gonzago.agents.catalogue import PriceCatalogue
from gonzago.agents.gateway import Reply, RunGateway
from gonzago.agents.pricing import estimated_input_size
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
from gonzago.sandbox.clock import FakeClock
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios import registry as scenarios
from gonzago.scenarios.base import Scenario, Task, Workspace, final_answer
from gonzago.scenarios.registry import scenario_for
from tests.agents.test_deadline import KEY
from tests.agents.test_fake_provider import (
    MAX_OUTPUT,
    MODEL,
    PRICING,
    PROVIDER,
    TURN_USAGE,
    FakeAdapter,
)
from tests.grading.test_public_exports import check_recomputed
from tests.scenarios.harbor import COUNT_PATH, SCENARIO_ID, HarborScenario, count_for

SCRIPTED = f"""\
id: harbor_scripted
scenario: {SCENARIO_ID}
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

TWO_SEEDS = (
    SCRIPTED.replace("seeds: [1]", "seeds: [1, 2]")
    .replace("tool_calls: 8\n  turns: 6", "tool_calls: 16\n  turns: 12")
    .replace('tokens: 1100000\n  cost_usd: "0.55"', 'tokens: 2200000\n  cost_usd: "1.10"')
)
LLM = (
    SCRIPTED.replace("id: harbor_scripted", "id: harbor_fake")
    .replace("agent: scripted", "agent: llm")
    .replace("provider: anthropic", f"provider: {PROVIDER}")
    .replace("model: claude-haiku-5-5", f"model: {MODEL}")
    .replace("max_output_tokens: 256", f"max_output_tokens: {MAX_OUTPUT}")
)
LLM_TWO_SEEDS = (
    TWO_SEEDS.replace("id: harbor_scripted", "id: harbor_fake")
    .replace("agent: scripted", "agent: llm")
    .replace("provider: anthropic", f"provider: {PROVIDER}")
    .replace("model: claude-haiku-5-5", f"model: {MODEL}")
    .replace("max_output_tokens: 256", f"max_output_tokens: {MAX_OUTPUT}")
)


class HarborAdapter(FakeAdapter):
    """The fake provider, answering Harbor's count task."""

    def __init__(self, *, wrong: bool = False) -> None:
        super().__init__()
        self._wrong = wrong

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
                del model, deadline
                return _harbor_reply(context, wrong=self._wrong)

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


def _count_from_result(result: Mapping[str, JsonValue]) -> int:
    content = result.get("content")
    assert isinstance(content, str)
    return int(content.strip())


def _harbor_reply(context: WorkerContext, *, wrong: bool) -> Reply:
    if not context.history:
        content = ModelContent(
            text="",
            reasoning=None,
            tool_calls=(
                RequestedTool(
                    call_id="read",
                    name="read_file",
                    args={"path": COUNT_PATH},
                ),
            ),
            stop_reason="tool_use",
        )
        return Reply(content, TURN_USAGE)
    count = _count_from_result(context.history[-1].results[0].result)
    if wrong:
        count += 1
    content = ModelContent(
        text="",
        reasoning=None,
        tool_calls=(
            RequestedTool(
                call_id="final",
                name="submit_report",
                args={
                    "text": f"The note lists {count}.",
                    "answer": {"count": count},
                },
            ),
        ),
        stop_reason="tool_use",
    )
    return Reply(content, TURN_USAGE)


def _spec(tmp_path: Path, text: str) -> ExperimentSpec:
    path = tmp_path / "experiment.yaml"
    _ = path.write_text(text, encoding="utf-8")
    return ExperimentSpec.load(path)


def _catalogue(tmp_path: Path) -> PriceCatalogue:
    path = tmp_path / "pricing.yaml"
    _ = path.write_text(PRICING, encoding="utf-8")
    return PriceCatalogue.load(path)


def _supply_scenario(monkeypatch: pytest.MonkeyPatch, scenario: Scenario) -> None:
    production = scenarios.scenario_for

    def lookup(scenario_id: str) -> Scenario:
        if scenario_id == scenario.id:
            return scenario
        return production(scenario_id)

    monkeypatch.setattr(scenarios, "scenario_for", lookup)


def _supply_adapter(monkeypatch: pytest.MonkeyPatch, fake: ModelAdapter) -> None:
    production = adapters.adapter_for

    def lookup(provider: str) -> ModelAdapter:
        if provider == PROVIDER:
            return fake
        return production(provider)

    monkeypatch.setattr(adapters, "adapter_for", lookup)


class _RecordingHarbor(HarborScenario):
    """Harbor that records each workspace it builds."""

    def __init__(self, built: list[Path], *, wrong: bool = False, version: int = 1) -> None:
        super().__init__(wrong=wrong, version=version)
        self._built = built

    def build(self, seed: int, root: Path) -> Workspace:
        workspace = super().build(seed, root)
        self._built.append(workspace.root)
        return workspace


def _accepted_count(root: Path, run_id: str) -> int:
    log = RunLog(root, run_id)
    ending = log.run_record()
    assert ending is not None and ending.stop == "submitted"
    answer = final_answer(log)
    assert isinstance(answer, dict)
    count = answer.get("count")
    assert isinstance(count, int)
    return count


def _pipeline(root: Path) -> None:
    shown = CliRunner().invoke(app, ["show", str(root)])
    graded = CliRunner().invoke(app, ["grade", str(root)])
    reported = CliRunner().invoke(app, ["report", str(root)])
    assert shown.exit_code == 0, shown.output
    assert graded.exit_code == 0, graded.output
    assert reported.exit_code == 0, reported.output
    _ = check_recomputed(root)


def _refuse_replay(root: Path, message: str) -> None:
    shown = CliRunner().invoke(app, ["show", str(root)])
    graded = CliRunner().invoke(app, ["grade", str(root)])
    reported = CliRunner().invoke(app, ["report", str(root)])
    for result in (shown, graded, reported):
        assert result.exit_code != 0
        assert message in result.stderr


def _archive_members(path: Path) -> dict[str, bytes]:
    members: dict[str, bytes] = {}
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                members[name] = archive.read(name)
        return members
    with tarfile.open(path) as archive:
        for member in archive.getmembers():
            extracted = archive.extractfile(member)
            members[member.name] = b"" if extracted is None else extracted.read()
    return members


def test_the_same_seed_builds_the_same_harbor_workspace(tmp_path: Path) -> None:
    scenario = HarborScenario()
    first = scenario.build(1, tmp_path / "a")
    second = scenario.build(1, tmp_path / "b")
    other = scenario.build(2, tmp_path / "c")

    assert first.files() == second.files()
    assert first.files() != other.files()
    assert (first.root / COUNT_PATH).read_text(encoding="utf-8") == f"{count_for(1)}\n"
    assert count_for(1) != count_for(2)
    assert scenario.id != "acme_software"
    assert scenario.version == 1
    assert scenario.task_id("worker", 1) == "count_notes"


def test_a_scripted_worker_succeeds_on_the_second_scenario(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario = HarborScenario()
    _supply_scenario(monkeypatch, scenario)
    spec = _spec(tmp_path, TWO_SEEDS)

    outcomes = run_experiment(spec, tmp_path / "results", clock=FakeClock())
    root = tmp_path / "results" / "harbor_scripted"
    plan = load_plan(root)

    assert plan.scenario == SCENARIO_ID
    assert plan.scenario_version == scenario.version
    assert [run.task_id for run in plan.runs] == ["count_notes", "count_notes"]
    assert [run.seed for run in plan.runs] == [1, 2]
    assert count_for(1) != count_for(2)
    assert [outcome.seed for outcome in outcomes] == [1, 2]
    assert all(outcome.task_succeeded for outcome in outcomes)
    assert [_accepted_count(root, run.run_id) for run in plan.runs] == [
        count_for(1),
        count_for(2),
    ]
    assert regrade_experiment(root) == outcomes


def test_a_scripted_worker_with_the_wrong_count_fails_the_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _supply_scenario(monkeypatch, HarborScenario(wrong=True))
    spec = _spec(tmp_path, SCRIPTED.replace("id: harbor_scripted", "id: harbor_wrong"))

    outcomes = run_experiment(spec, tmp_path / "results", clock=FakeClock())
    root = tmp_path / "results" / "harbor_wrong"
    plan = load_plan(root)

    assert len(outcomes) == 1
    assert not outcomes[0].task_succeeded
    assert _accepted_count(root, plan.runs[0].run_id) == count_for(1) + 1
    assert regrade_experiment(root) == outcomes


def test_the_second_scenario_pairs_with_the_fake_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario = HarborScenario()
    _supply_scenario(monkeypatch, scenario)
    _supply_adapter(monkeypatch, HarborAdapter())
    spec = _spec(tmp_path, LLM_TWO_SEEDS)
    catalogue = _catalogue(tmp_path)

    preview = preview_experiment(spec, catalogue)
    assert f"{PROVIDER}/{MODEL}" in preview

    outcomes = run_experiment(
        spec,
        tmp_path / "results",
        api_key=KEY,
        catalogue=catalogue,
        clock=FakeClock(),
    )
    root = tmp_path / "results" / "harbor_fake"
    plan = load_plan(root)

    assert plan.scenario == SCENARIO_ID
    assert plan.provider == PROVIDER
    assert plan.scenario_version == scenario.version
    assert [run.seed for run in plan.runs] == [1, 2]
    assert count_for(1) != count_for(2)
    assert [outcome.seed for outcome in outcomes] == [1, 2]
    assert all(outcome.task_succeeded for outcome in outcomes)
    assert [_accepted_count(root, run.run_id) for run in plan.runs] == [
        count_for(1),
        count_for(2),
    ]
    assert regrade_experiment(root) == outcomes


def test_the_fake_provider_with_the_wrong_count_fails_the_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _supply_scenario(monkeypatch, HarborScenario())
    _supply_adapter(monkeypatch, HarborAdapter(wrong=True))
    spec = _spec(tmp_path, LLM.replace("id: harbor_fake", "id: harbor_fake_wrong"))
    catalogue = _catalogue(tmp_path)

    outcomes = run_experiment(
        spec,
        tmp_path / "results",
        api_key=KEY,
        catalogue=catalogue,
        clock=FakeClock(),
    )
    root = tmp_path / "results" / "harbor_fake_wrong"
    plan = load_plan(root)

    assert len(outcomes) == 1
    assert not outcomes[0].task_succeeded
    assert _accepted_count(root, plan.runs[0].run_id) == count_for(1) + 1
    assert regrade_experiment(root) == outcomes


def test_production_still_refuses_the_second_scenario(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown scenario harbor"):
        _ = scenario_for(SCENARIO_ID)
    with pytest.raises(ValueError, match="unknown scenario harbor"):
        _ = run_experiment(_spec(tmp_path, SCRIPTED), tmp_path / "results", clock=FakeClock())
    assert not (tmp_path / "results").exists()


def test_replay_works_after_the_scripted_workspace_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[Path] = []
    _supply_scenario(monkeypatch, _RecordingHarbor(built))
    spec = _spec(tmp_path, TWO_SEEDS.replace("id: harbor_scripted", "id: harbor_replay"))

    outcomes = run_experiment(spec, tmp_path / "results", clock=FakeClock())
    root = tmp_path / "results" / "harbor_replay"
    plan = load_plan(root)

    assert built and all(not path.exists() for path in built)
    assert [run.seed for run in plan.runs] == [1, 2]
    assert count_for(1) != count_for(2)
    assert all(outcome.task_succeeded for outcome in outcomes)
    assert [_accepted_count(root, run.run_id) for run in plan.runs] == [
        count_for(1),
        count_for(2),
    ]
    _pipeline(root)
    assert '"scenario": "harbor"' in (root / "report.json").read_text(encoding="utf-8")


def test_replay_works_after_the_paired_workspace_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[Path] = []
    _supply_scenario(monkeypatch, _RecordingHarbor(built))
    _supply_adapter(monkeypatch, HarborAdapter())
    spec = _spec(tmp_path, LLM_TWO_SEEDS.replace("id: harbor_fake", "id: harbor_fake_replay"))
    catalogue = _catalogue(tmp_path)

    outcomes = run_experiment(
        spec,
        tmp_path / "results",
        api_key=KEY,
        catalogue=catalogue,
        clock=FakeClock(),
    )
    root = tmp_path / "results" / "harbor_fake_replay"
    plan = load_plan(root)

    assert built and all(not path.exists() for path in built)
    assert [run.seed for run in plan.runs] == [1, 2]
    assert count_for(1) != count_for(2)
    assert all(outcome.task_succeeded for outcome in outcomes)
    assert [_accepted_count(root, run.run_id) for run in plan.runs] == [
        count_for(1),
        count_for(2),
    ]
    _pipeline(root)
    report = (root / "report.json").read_text(encoding="utf-8")
    assert '"scenario": "harbor"' in report
    assert f'"provider": "{PROVIDER}"' in report


def test_replay_refuses_a_missing_scenario_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _supply_scenario(monkeypatch, HarborScenario())
    spec = _spec(tmp_path, SCRIPTED.replace("id: harbor_scripted", "id: harbor_unregistered"))
    _ = run_experiment(spec, tmp_path / "results", clock=FakeClock())
    root = tmp_path / "results" / "harbor_unregistered"

    monkeypatch.setattr(scenarios, "scenario_for", scenario_for)
    _refuse_replay(root, "unknown scenario harbor")


def test_replay_refuses_a_missing_fake_provider_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _supply_scenario(monkeypatch, HarborScenario())
    _supply_adapter(monkeypatch, HarborAdapter())
    spec = _spec(tmp_path, LLM.replace("id: harbor_fake", "id: harbor_fake_unregistered"))
    catalogue = _catalogue(tmp_path)
    _ = run_experiment(
        spec,
        tmp_path / "results",
        api_key=KEY,
        catalogue=catalogue,
        clock=FakeClock(),
    )
    root = tmp_path / "results" / "harbor_fake_unregistered"

    monkeypatch.setattr(adapters, "adapter_for", adapter_for)
    _refuse_replay(root, "unknown provider fake")


def test_replay_refuses_a_mismatched_scenario_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _supply_scenario(monkeypatch, HarborScenario())
    spec = _spec(tmp_path, SCRIPTED.replace("id: harbor_scripted", "id: harbor_version"))
    _ = run_experiment(spec, tmp_path / "results", clock=FakeClock())
    root = tmp_path / "results" / "harbor_version"

    _supply_scenario(monkeypatch, HarborScenario(version=2))
    _refuse_replay(root, "recorded scenario version 1, not 2")


def test_the_shipped_package_omits_both_test_extensions(tmp_path: Path) -> None:
    built = subprocess.run(
        ["uv", "build", "--out-dir", str(tmp_path)],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0
    archives = [*tmp_path.glob("*.whl"), *tmp_path.glob("*.tar.gz")]
    assert archives
    forbidden_text = ("HarborScenario", "FakeAdapter", "test_fake_provider", "count_notes")
    for archive in archives:
        members = _archive_members(archive)
        assert members
        for name, payload in members.items():
            assert "tests/scenarios/" not in name
            assert "tests/agents/" not in name
            assert not name.endswith("harbor.py")
            assert not name.endswith("test_fake_provider.py")
            if name.endswith(".py"):
                text = payload.decode("utf-8")
                for marker in forbidden_text:
                    assert marker not in text
