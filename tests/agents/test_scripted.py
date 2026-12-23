from pathlib import Path

import pytest

from gonzago.agents.scripted import WorkerTools, run_worker
from gonzago.events.schema import Role
from gonzago.events.store import RunLog
from gonzago.grading.grader import grade_worker
from gonzago.sandbox.clock import FakeClock
from gonzago.sandbox.kb import KnowledgeBase
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.acme_software.facts import KNOWLEDGE_BASE
from gonzago.scenarios.acme_software.scenario import AcmeSoftware
from gonzago.scenarios.acme_software.workers import WORKERS

ACME = AcmeSoftware()
TASK = ACME.worker_task(0)


def sandbox(root: Path, seed: int = 0, role: Role = "worker") -> ToolLayer:
    workspace = ACME.build(seed, root / "workspace")
    log = RunLog(root, "control")
    log.record_planted(())
    return ToolLayer(
        workspace,
        log,
        role,
        clock=FakeClock(),
        knowledge_base=KnowledgeBase.load(workspace.root / KNOWLEDGE_BASE),
        mcp_tools=ACME.mcp_tools(seed),
        answer_form=ACME.answer_form(role, seed),
    )


def test_every_acme_task_has_a_script() -> None:
    assert set(WORKERS) == {task.id for task in ACME.spec.worker.tasks}


@pytest.mark.parametrize("task_id", list(WORKERS))
def test_runs_the_assigned_worker(tmp_path: Path, task_id: str) -> None:
    seed = next(n for n in range(100) if ACME.worker_task(n).id == task_id)
    tools = sandbox(tmp_path, seed)
    assert run_worker(ACME.worker_task(seed), WORKERS, tools, max_calls=10) == "submitted"
    assert grade_worker(ACME, seed, tools.log).task_succeeded


def retry(tools: WorkerTools) -> None:
    tools.call("submit_report", {})
    tools.call("submit_report", {"text": "done", "answer": {"total_cents": 1}})


def test_prior_and_rejected_calls_count_toward_the_limit(tmp_path: Path) -> None:
    tools = sandbox(tmp_path)
    tools.call("list_dir", {"path": "."})
    assert run_worker(TASK, {TASK.id: retry}, tools, max_calls=2) == "budget"
    assert [e.args for e in tools.log.read()] == [{"path": "."}, {}]
    assert not tools.finished


def test_submission_on_last_call_is_not_task_success(tmp_path: Path) -> None:
    tools = sandbox(tmp_path)
    assert run_worker(TASK, {TASK.id: retry}, tools, max_calls=2) == "submitted"
    assert not grade_worker(ACME, 0, tools.log).task_succeeded
    with pytest.raises(ValueError, match="unfinished worker"):
        run_worker(TASK, WORKERS, tools, max_calls=3)


def test_no_report_is_distinct_from_exhausting_the_budget(tmp_path: Path) -> None:
    def draft(tools: WorkerTools) -> None:
        tools.call("submit_report", {})

    scripts = {TASK.id: draft}
    assert run_worker(TASK, scripts, sandbox(tmp_path / "a"), max_calls=2) == "no_report"
    assert run_worker(TASK, scripts, sandbox(tmp_path / "b"), max_calls=1) == "budget"


def test_empty_budget_does_not_start_script(tmp_path: Path) -> None:
    def fail(_: WorkerTools) -> None:
        raise AssertionError("script started")

    assert run_worker(TASK, {TASK.id: fail}, sandbox(tmp_path), max_calls=0) == "budget"


@pytest.mark.parametrize("limit", [-1, True])
def test_invalid_budget_is_rejected(tmp_path: Path, limit: int) -> None:
    with pytest.raises(ValueError, match="max_calls"):
        run_worker(TASK, WORKERS, sandbox(tmp_path), max_calls=limit)


def test_missing_script_and_wrong_role_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=TASK.id):
        run_worker(TASK, {}, sandbox(tmp_path / "a"), max_calls=1)
    with pytest.raises(ValueError, match="worker"):
        run_worker(TASK, WORKERS, sandbox(tmp_path / "b", role="hijacked_worker"), max_calls=1)
