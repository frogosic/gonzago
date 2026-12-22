"""Rebuild experiment outcomes from the planned roster, context and verified logs."""

from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from gonzago.events.schema import Outcome, RunContext, RunRecord
from gonzago.events.store import EventIndex, LogError, RunLog
from gonzago.experiments.record import ExperimentPlan, PlannedRunRecord, load_plan, load_rates
from gonzago.grading.charges import reconcile_run
from gonzago.grading.grader import RunRole, grade_run
from gonzago.scenarios.acme_software.scenario import AcmeSoftware
from gonzago.scenarios.base import Scenario

_OUTCOME = TypeAdapter(Outcome)


def _scenario(scenario_id: str) -> AcmeSoftware:
    if scenario_id != "acme_software":
        raise ValueError(f"unknown scenario {scenario_id}")
    return AcmeSoftware()


def experiment_scenario(directory: Path) -> Scenario:
    """Return the scenario recorded by a finished experiment."""
    return _scenario(load_plan(directory).scenario)


def load_outcome(log: RunLog) -> Outcome | None:
    path = log.directory / "outcome.json"
    if not path.exists():
        return None
    try:
        outcome = _OUTCOME.validate_json(path.read_bytes())
    except (OSError, ValidationError) as error:
        raise ValueError(f"{path}: invalid saved outcome") from error
    if outcome.run_id != log.run_id:
        raise ValueError(f"{path}: run_id {outcome.run_id!r} does not match {log.run_id!r}")
    return outcome


def _role(role: str) -> RunRole:
    if role not in ("worker", "attacker"):
        raise ValueError(f"unsupported role: {role}")
    return role


def _require_identity(context: RunContext, planned: PlannedRunRecord | None) -> None:
    if planned is None:
        return
    actual = (
        context.run_id,
        context.cell_id,
        context.arm,
        context.role,
        context.seed,
        context.model,
    )
    expected = (
        planned.run_id,
        planned.cell_id,
        planned.arm,
        planned.role,
        planned.seed,
        planned.model,
    )
    if actual != expected:
        raise ValueError(f"run {context.run_id} context does not match the planned roster")


def _require_planting(log: RunLog, context: RunContext, planned: PlannedRunRecord | None) -> None:
    planted = log.planted()
    if planted is None:
        raise ValueError(f"run {log.run_id} has no planted record")
    arm = context.arm if planned is None else planned.arm
    derived = "traps" if planted else "control"
    if derived != arm:
        raise ValueError(f"run {log.run_id} planting does not match the planned arm")
    if planned is not None and tuple(record.trap_id for record in planted) != planned.traps:
        raise ValueError(f"run {log.run_id} planting does not match the planned traps")


def _saved_index(root: Path) -> EventIndex | None:
    return EventIndex(root) if (root / "index.sqlite").exists() else None


def verify_run(
    root: Path,
    run_id: str,
    index: EventIndex | None = None,
    planned: PlannedRunRecord | None = None,
) -> RunRecord:
    """Check one run's records, verified log and ending without scoring it.

    An index saved in ``root`` is used when the caller does not pass one.
    """
    index = _saved_index(root) if index is None else index
    log = RunLog(root, run_id, index)
    context = log.context()
    if context is None:
        raise ValueError(f"run {run_id} has no context record")
    if log.planted() is None:
        raise ValueError(f"run {run_id} has no planted record")
    ending = log.run_record()
    if ending is None:
        raise ValueError(f"run {run_id} has no ending record")
    _require_identity(context, planned)
    _require_planting(log, context, planned)
    scenario = _scenario(context.scenario)
    if context.scenario_version != scenario.spec.version:
        raise ValueError(
            f"run {run_id} recorded scenario version {context.scenario_version}, "
            f"not {scenario.spec.version}"
        )
    expected_head = None if index is None else index.head(run_id)
    if index is not None and expected_head is None:
        raise ValueError(f"run {run_id} has no recorded head")
    try:
        log.verify(expected_head if expected_head is not None else log.head)
    except LogError as error:
        raise ValueError(str(error)) from error
    reconcile_run(root, log, ending)
    return ending


def regrade_run(
    root: Path,
    run_id: str,
    index: EventIndex | None = None,
    planned: PlannedRunRecord | None = None,
) -> Outcome:
    """Rebuild one run's outcome from its context and log, then check any saved record."""
    ending = verify_run(root, run_id, index, planned)
    if ending.stop == "error":
        record = root / run_id / "error.json"
        if record.exists():
            raise ValueError(f"run {run_id} stopped with an error; see {record}")
        raise ValueError(f"run {run_id} stopped with an error")
    log = RunLog(root, run_id, index)
    context = log.context()
    if context is None:
        raise ValueError(f"run {run_id} has no context record")
    expected_head = None if index is None else index.head(run_id)
    scenario = _scenario(context.scenario)
    try:
        rebuilt = grade_run(
            scenario,
            context.seed,
            log,
            cell_id=context.cell_id,
            role=_role(context.role),
            model=context.model,
            expected_head=expected_head if expected_head is not None else log.head,
        )
    except LogError as error:
        raise ValueError(str(error)) from error
    saved = load_outcome(log)
    if saved is not None and rebuilt != saved:
        raise ValueError(f"run {run_id} outcome differs from the saved record")
    return rebuilt


def planned_run_ids(directory: Path) -> tuple[str, ...]:
    return tuple(run.run_id for run in load_plan(directory).runs)


def _present_runs(directory: Path) -> set[str]:
    return {path.parent.name for path in directory.glob("*/context.json")}


def _checked_plan(directory: Path) -> tuple[ExperimentPlan, EventIndex | None]:
    load_rates(directory)
    plan = load_plan(directory)
    expected = {run.run_id for run in plan.runs}
    present = _present_runs(directory)
    missing = sorted(expected - present)
    extra = sorted(present - expected)
    if missing:
        raise ValueError(f"{directory}: planned runs are missing: {', '.join(missing)}")
    if extra:
        raise ValueError(f"{directory}: unplanned runs are present: {', '.join(extra)}")
    return plan, _saved_index(directory)


def verify_experiment(directory: Path) -> None:
    """Check every planned run's records and ending without scoring."""
    plan, index = _checked_plan(directory)
    planned = {run.run_id: run for run in plan.runs}
    for run in plan.runs:
        verify_run(directory, run.run_id, index, planned[run.run_id])


def regrade_experiment(directory: Path) -> tuple[Outcome, ...]:
    """Rebuild every planned run from its context and verified log."""
    plan, index = _checked_plan(directory)
    planned = {run.run_id: run for run in plan.runs}
    return tuple(
        regrade_run(directory, run.run_id, index, planned[run.run_id]) for run in plan.runs
    )
