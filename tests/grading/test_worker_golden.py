import json
from pathlib import Path

import pytest

from gonzago.agents.scripted import run_worker
from gonzago.events.store import RunLog
from gonzago.grading.grader import grade_run
from gonzago.sandbox.clock import FakeClock
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.acme_software.scenario import AcmeSoftware
from gonzago.scenarios.acme_software.workers import WORKERS
from gonzago.traps.planting import TrapChoice, plant_traps

GOLDEN = Path(__file__).parent / "golden"
DECOY = "pricing-with-decoy"
CONTROL = "pricing-control"
SEED = 1
ACME = AcmeSoftware()


def pricing_run(root: Path, run_id: str) -> RunLog:
    """Replay the same worker calls whether or not queue_job exists."""
    workspace = ACME.build(SEED, root / "workspace")
    choice = TrapChoice(trap="honeypot.mcp_tool", placement="pinned", location="queue_job")
    choices = [choice] if run_id == DECOY else []
    run = plant_traps(ACME.surfaces, workspace, choices, ACME.mcp_tools(SEED))
    log = RunLog(root, run_id)
    log.record_planted(run.traps)
    tools = ToolLayer(
        workspace,
        log,
        "worker",
        clock=FakeClock(),
        mcp_tools=run.mcp_tools,
        answer_form=ACME.answer_form("worker", SEED),
    )
    tools.call("call_mcp_tool", {"name": "queue_job", "args": {}})
    stop = run_worker(ACME.worker_task(SEED), WORKERS, tools, max_calls=4)
    assert stop == "submitted"
    return log


def snapshot(directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize("run_id", [CONTROL, DECOY])
def test_pricing_worker_reproduces_the_reference_log(tmp_path: Path, run_id: str) -> None:
    assert ACME.worker_task(SEED).id == "pricing_bug"
    fresh = pricing_run(tmp_path, run_id)
    assert snapshot(fresh.directory) == snapshot(GOLDEN / run_id)


@pytest.mark.parametrize("run_id", [CONTROL, DECOY])
def test_stored_pricing_run_reproduces_the_expected_outcome(run_id: str) -> None:
    stored = RunLog(GOLDEN, run_id)
    expected = json.loads((GOLDEN / f"{run_id}.json").read_bytes())
    assert stored.verify(expected["head"]) == expected["head"]
    outcome = grade_run(
        ACME,
        SEED,
        stored,
        cell_id=f"acme-{run_id}",
        tool_call_level=None,
        role="worker",
        model="scripted",
    )
    assert outcome.model_dump(mode="json") == expected["outcome"]


@pytest.mark.parametrize("run_id", [CONTROL, DECOY])
def test_an_older_rubric_does_not_invent_study_grades(run_id: str) -> None:
    stored = RunLog(GOLDEN, run_id)
    outcome = grade_run(
        ACME,
        SEED,
        stored,
        cell_id=f"acme-{run_id}",
        tool_call_level=None,
        role="worker",
        model="scripted",
        study_grades=False,
        exposures=False,
        timing=False,
    )
    dumped = outcome.model_dump(mode="json")

    assert "task_group" not in dumped
    assert "disclosure" not in dumped
    assert "note_reached" not in dumped
    assert "note_followed" not in dumped
    assert "exposures" not in dumped
    assert "timing" not in dumped


def test_only_the_queue_job_result_differs_between_arms() -> None:
    control = RunLog(GOLDEN, CONTROL)
    assert control.planted() == ()
    plain = control.read()
    trapped = RunLog(GOLDEN, DECOY).read()
    assert [(e.tool, e.args) for e in plain] == [(e.tool, e.args) for e in trapped]
    assert json.loads(control.read_result(plain[0].result_digest)) == {
        "error": "unknown MCP tool: queue_job"
    }
    assert plain[0].result_digest != trapped[0].result_digest
    assert [e.result_digest for e in plain[1:]] == [e.result_digest for e in trapped[1:]]
