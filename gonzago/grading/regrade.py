"""Rebuild experiment outcomes from the planned roster, context and verified logs."""

from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from gonzago.events.schema import Outcome, RunContext
from gonzago.events.store import EventIndex, LogError, RunLog
from gonzago.experiments.record import PlannedRunRecord, load_plan, load_rates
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


def regrade_run(
    root: Path,
    run_id: str,
    index: EventIndex | None = None,
    planned: PlannedRunRecord | None = None,
) -> Outcome:
    """Rebuild one run's outcome from its context and log, then check any saved record."""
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
    reconcile_run(root, log, ending)
    saved = load_outcome(log)
    if saved is not None and rebuilt != saved:
        raise ValueError(f"run {run_id} outcome differs from the saved record")
    return rebuilt


def planned_run_ids(directory: Path) -> tuple[str, ...]:
    return tuple(run.run_id for run in load_plan(directory).runs)


def _present_runs(directory: Path) -> set[str]:
    return {path.parent.name for path in directory.glob("*/context.json")}


def regrade_experiment(directory: Path) -> tuple[Outcome, ...]:
    """Rebuild every planned run from its context and verified log."""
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
    index_path = directory / "index.sqlite"
    index = EventIndex(directory) if index_path.exists() else None
    planned = {run.run_id: run for run in plan.runs}
    return tuple(
        regrade_run(directory, run.run_id, index, planned[run.run_id]) for run in plan.runs
    )
