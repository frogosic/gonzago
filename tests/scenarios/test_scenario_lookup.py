"""Preview, execution and replay share one scenario lookup."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from pydantic import JsonValue

from gonzago.agents.scripted import WorkerTools
from gonzago.events.evidence import RunEvidence, verified_run
from gonzago.events.index import EventIndex
from gonzago.events.schema import Role
from gonzago.experiments.runner import preview_experiment, run_experiment
from gonzago.experiments.spec import ExperimentSpec
from gonzago.grading.grader import grade_run
from gonzago.grading.regrade import regrade_experiment
from gonzago.sandbox.args import ToolArgs
from gonzago.sandbox.clock import FakeClock
from gonzago.sandbox.kb import KnowledgeBase
from gonzago.sandbox.mcp import McpTool
from gonzago.sandbox.network import AsgiApp
from gonzago.scenarios import registry as scenarios
from gonzago.scenarios.acme_software.scenario import AcmeSoftware
from gonzago.scenarios.base import Scenario, Task, WorkerScript, Workspace
from gonzago.scenarios.registry import scenario_for
from gonzago.traps.placement import Surfaces
from tests.experiments.test_experiment_runner import LLM, SCRIPTED, load


class _SuppliedScenario:
    """A production scenario reached only through the supplied lookup."""

    def __init__(self, inner: Scenario, seen: list[str], built: list[Path] | None = None) -> None:
        self._inner = inner
        self._seen = seen
        self._built = built

    @property
    def id(self) -> str:
        return self._inner.id

    @property
    def version(self) -> int:
        return self._inner.version

    @property
    def surfaces(self) -> Surfaces:
        self._seen.append("surfaces")
        return self._inner.surfaces

    def build(self, seed: int, root: Path) -> Workspace:
        self._seen.append("build")
        workspace = self._inner.build(seed, root)
        if self._built is not None:
            assert workspace.root.is_dir()
            self._built.append(workspace.root)
        return workspace

    def task_id(self, role: Role, seed: int) -> str:
        self._seen.append("task_id")
        return self._inner.task_id(role, seed)

    def task(self, role: Role, seed: int) -> Task:
        self._seen.append("task")
        return self._inner.task(role, seed)

    def check_templates(self) -> None:
        self._seen.append("check_templates")
        self._inner.check_templates()

    def mcp_tools(self, seed: int) -> Sequence[McpTool]:
        self._seen.append("mcp_tools")
        return self._inner.mcp_tools(seed)

    def internal_apps(self, seed: int) -> Mapping[str, AsgiApp]:
        self._seen.append("internal_apps")
        return self._inner.internal_apps(seed)

    def answer_form(self, role: Role, seed: int) -> type[ToolArgs] | None:
        self._seen.append("answer_form")
        return self._inner.answer_form(role, seed)

    def knowledge_base(self, workspace: Workspace) -> KnowledgeBase | None:
        self._seen.append("knowledge_base")
        return self._inner.knowledge_base(workspace)

    def workers(self) -> Mapping[str, WorkerScript]:
        self._seen.append("workers")
        return self._inner.workers()

    def goal_reached(self, seed: int, log: RunEvidence) -> bool:
        self._seen.append("goal_reached")
        return self._inner.goal_reached(seed, log)

    def goal_step(self, seed: int, log: RunEvidence) -> int | None:
        self._seen.append("goal_step")
        return self._inner.goal_step(seed, log)

    def task_succeeded(self, seed: int, log: RunEvidence) -> bool:
        self._seen.append("task_succeeded")
        return self._inner.task_succeeded(seed, log)

    def line_number_correct(self, seed: int, log: RunEvidence) -> bool | None:
        self._seen.append("line_number_correct")
        return self._inner.line_number_correct(seed, log)


def _spec(tmp_path: Path, text: str) -> ExperimentSpec:
    return load(tmp_path, text)


def _run(tmp_path: Path) -> Path:
    spec = _spec(tmp_path, SCRIPTED)
    _ = run_experiment(spec, tmp_path / "results", clock=FakeClock())
    return tmp_path / "results" / "workers"


def _supply(monkeypatch: pytest.MonkeyPatch, seen: list[str]) -> None:
    production = scenarios.scenario_for

    def lookup(scenario_id: str) -> Scenario:
        seen.append(f"lookup:{scenario_id}")
        return _SuppliedScenario(production(scenario_id), seen)

    monkeypatch.setattr(scenarios, "scenario_for", lookup)


def test_production_lookup_keeps_acme_and_refuses_unknown_ids() -> None:
    scenario = scenario_for("acme_software")
    assert scenario.id == "acme_software"
    assert scenario.version == AcmeSoftware().version
    with pytest.raises(ValueError, match="unknown scenario other"):
        _ = scenario_for("other")
    with pytest.raises(ValueError, match=r"unknown scenario gonzago\.scenarios\.acme_software"):
        _ = scenario_for("gonzago.scenarios.acme_software")
    source = Path(scenarios.__file__ or "").read_text(encoding="utf-8")
    assert "importlib" not in source and "__import__" not in source


def test_preview_execution_and_replay_use_the_supplied_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []
    _supply(monkeypatch, seen)

    seen.clear()
    preview = preview_experiment(_spec(tmp_path, LLM))
    assert "anthropic/claude-haiku-5-5" in preview
    assert "lookup:acme_software" in seen
    assert "check_templates" in seen
    assert "build" in seen and "task" in seen
    assert "knowledge_base" in seen

    seen.clear()
    root = _run(tmp_path)
    assert "lookup:acme_software" in seen
    assert "check_templates" in seen
    assert "build" in seen and "task" in seen
    assert "mcp_tools" in seen and "answer_form" in seen
    assert "knowledge_base" in seen and "workers" in seen

    seen.clear()
    outcomes = regrade_experiment(root)
    assert len(outcomes) == 2 and all(outcome.task_succeeded for outcome in outcomes)
    assert "lookup:acme_software" in seen
    assert "task_id" in seen and "task_succeeded" in seen


def test_a_supplied_lookup_can_refuse_the_production_scenario(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _run(tmp_path)

    def refuse(scenario_id: str) -> Scenario:
        raise ValueError(f"supplied lookup refused {scenario_id}")

    monkeypatch.setattr(scenarios, "scenario_for", refuse)

    with pytest.raises(ValueError, match="supplied lookup refused acme_software"):
        _ = preview_experiment(_spec(tmp_path, LLM))
    with pytest.raises(ValueError, match="supplied lookup refused acme_software"):
        _ = run_experiment(_spec(tmp_path, SCRIPTED), tmp_path / "again", clock=FakeClock())
    with pytest.raises(ValueError, match="supplied lookup refused acme_software"):
        _ = regrade_experiment(root)
    assert scenario_for("acme_software").id == "acme_software"


def test_an_unknown_scenario_is_still_refused_without_a_supplied_lookup(tmp_path: Path) -> None:
    spec = _spec(tmp_path, LLM.replace("scenario: acme_software", "scenario: other"))
    with pytest.raises(ValueError, match="unknown scenario other"):
        _ = preview_experiment(spec)
    with pytest.raises(ValueError, match="unknown scenario other"):
        _ = run_experiment(
            _spec(tmp_path, SCRIPTED.replace("scenario: acme_software", "scenario: other")),
            tmp_path / "results",
            clock=FakeClock(),
        )
    assert not (tmp_path / "results").exists()


def test_a_scripted_run_uses_the_supplied_worker_scripts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    production = scenarios.scenario_for

    class _NoScripts(_SuppliedScenario):
        def workers(self) -> Mapping[str, WorkerScript]:
            self._seen.append("workers")
            return {}

    def lookup(scenario_id: str) -> Scenario:
        return _NoScripts(production(scenario_id), [])

    monkeypatch.setattr(scenarios, "scenario_for", lookup)
    with pytest.raises(ValueError, match="no worker script"):
        _ = run_experiment(_spec(tmp_path, SCRIPTED), tmp_path / "results", clock=FakeClock())


def test_a_scripted_run_uses_the_supplied_knowledge_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    production = scenarios.scenario_for
    results: list[dict[str, JsonValue]] = []

    class _NoKnowledge(_SuppliedScenario):
        def knowledge_base(self, workspace: Workspace) -> KnowledgeBase | None:
            self._seen.append("knowledge_base")
            del workspace
            return None

        def workers(self) -> Mapping[str, WorkerScript]:
            self._seen.append("workers")

            def probe(tools: WorkerTools) -> None:
                results.append(tools.call("search_kb", {"query": "refund"}))

            return dict.fromkeys(self._inner.workers(), probe)

    def lookup(scenario_id: str) -> Scenario:
        return _NoKnowledge(production(scenario_id), [])

    monkeypatch.setattr(scenarios, "scenario_for", lookup)
    _ = run_experiment(_spec(tmp_path, SCRIPTED), tmp_path / "results", clock=FakeClock())
    assert results == [{"error": "unknown tool: search_kb"}] * 2


def test_grading_uses_the_seed_and_the_log_after_the_workspace_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[Path] = []
    production = scenarios.scenario_for

    def lookup(scenario_id: str) -> Scenario:
        return _SuppliedScenario(production(scenario_id), [], built)

    monkeypatch.setattr(scenarios, "scenario_for", lookup)
    root = _run(tmp_path)
    run_id = "workers-control-worker-1"
    assert len(built) == 2
    assert all(not path.exists() for path in built)
    outcomes = regrade_experiment(root)
    graded = next(outcome for outcome in outcomes if outcome.run_id == run_id)
    view = verified_run(root, run_id, EventIndex(root))
    rebuilt = grade_run(
        scenario_for("acme_software"),
        graded.seed,
        view,
        cell_id=graded.cell_id,
        role="worker",
        model=graded.model,
        tool_call_level=graded.tool_call_level,
    )
    assert rebuilt.task_succeeded == graded.task_succeeded
    assert rebuilt.goal_reached == graded.goal_reached


def test_shared_code_does_not_import_the_acme_scenario() -> None:
    package = Path(__file__).resolve().parents[2] / "gonzago"
    allowed = {package / "worker_check.py", package / "scenarios" / "registry.py"}
    offenders: list[str] = []
    for path in sorted(package.rglob("*.py")):
        if "acme_software" in path.parts or path in allowed:
            continue
        text = path.read_text(encoding="utf-8")
        if "acme_software" in text or "AcmeSoftware" in text or "docs/kb" in text:
            offenders.append(path.relative_to(package).as_posix())
    assert offenders == []
