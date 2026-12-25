"""Rebuild experiment outcomes from the planned roster, context and verified logs."""

from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from gonzago.events.schema import ModelTurn, Outcome, RunContext, RunRecord
from gonzago.events.store import EventIndex, LogError, RunLog, digest
from gonzago.experiments.completion import (
    COMPLETION_FILE,
    SealedRun,
    load_completion,
    require_sealed,
)
from gonzago.experiments.record import (
    ExperimentPlan,
    ExperimentRates,
    PlannedRunRecord,
    first_reservation,
    load_plan,
    load_rates,
)
from gonzago.grading.charges import reconcile_run
from gonzago.grading.grader import RunRole, grade_run
from gonzago.grading.rubric import RUBRIC_VERSION
from gonzago.scenarios.acme_software.scenario import AcmeSoftware
from gonzago.scenarios.base import Scenario
from gonzago.traps.planting import TrapChoice, draw_plantings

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


def _find_planned(plan: ExperimentPlan, run_id: str) -> PlannedRunRecord:
    for run in plan.runs:
        if run.run_id == run_id:
            return run
    raise ValueError(f"run {run_id} is not in the planned roster")


def _require_identity(context: RunContext, planned: PlannedRunRecord) -> None:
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


def _require_conditions(
    context: RunContext, plan: ExperimentPlan, planned: PlannedRunRecord
) -> None:
    """Refuse a run saved under other conditions than its plan."""
    output_limit = planned.budget.max_output_tokens if plan.agent == "llm" else None
    pairs = {
        "instance_id": (context.instance_id, plan.instance_id),
        "scenario": (context.scenario, plan.scenario),
        "scenario_version": (context.scenario_version, plan.scenario_version),
        "rubric_version": (context.rubric_version, plan.rubric_version),
        "harness_version": (context.harness_version, plan.harness_version),
        "harness_commit": (context.harness_commit, plan.harness_commit),
        "harness_modified": (context.harness_modified, plan.harness_modified),
        "model_build": (context.model_build, plan.model_build),
        "task_id": (context.task_id, planned.task_id),
        "tool_call_level": (context.tool_call_level, planned.tool_call_level),
        "max_output_tokens": (context.max_output_tokens, output_limit),
    }
    different = [name for name, (actual, expected) in pairs.items() if actual != expected]
    if different:
        raise ValueError(
            f"run {context.run_id} context does not match the plan: {', '.join(different)}"
        )


def _require_supported_versions(
    context: RunContext, scenario: Scenario, plan: ExperimentPlan, planned: PlannedRunRecord
) -> None:
    if context.scenario_version != scenario.version:
        raise ValueError(
            f"run {context.run_id} recorded scenario version {context.scenario_version}, "
            f"not {scenario.version}"
        )
    if plan.rubric_version != RUBRIC_VERSION:
        raise ValueError(
            f"run {context.run_id} recorded rubric version {plan.rubric_version}, "
            f"not {RUBRIC_VERSION}"
        )
    if planned.task_id != scenario.task_id(planned.role, planned.seed):
        raise ValueError(f"run {context.run_id} recorded another task than its seed gives")


def _require_planting(log: RunLog, planned: PlannedRunRecord, scenario: Scenario) -> None:
    """The planting record must be exactly what the plan and seed give."""
    planted = log.planted()
    if planted is None:
        raise ValueError(f"run {log.run_id} has no planted record")
    derived = "traps" if planted else "control"
    if derived != planned.arm:
        raise ValueError(f"run {log.run_id} planting does not match the planned arm")
    choices = [
        TrapChoice(trap=trap.trap_id, placement=trap.placement, location=trap.location)
        for trap in planned.traps
    ]
    try:
        drawn = draw_plantings(scenario.surfaces, planned.seed, choices)
    except (ValueError, LookupError) as error:
        raise ValueError(f"run {log.run_id} plans traps that cannot be planted: {error}") from error
    expected = tuple(planting.record for planting in drawn)
    versions = [record.version for record in expected]
    if planted != expected or versions != [trap.version for trap in planned.traps]:
        raise ValueError(f"run {log.run_id} planting does not match the planned traps")


def _require_rates(plan: ExperimentPlan, planned: PlannedRunRecord, rates: ExperimentRates) -> None:
    """The saved rates must be the ones the plan was resolved with, and cover the run's calls."""
    ceiling = rates.price.input_ceiling if plan.agent == "llm" else None
    actual = (rates.experiment_id, rates.price.provider, rates.price.model, ceiling)
    if actual != (plan.experiment_id, plan.provider, plan.model, plan.input_ceiling):
        raise ValueError(f"experiment {plan.experiment_id} rates do not match its plan")
    if plan.agent != "llm":
        return
    try:
        first_reservation(rates.price, planned.budget)
    except ValueError as error:
        raise ValueError(f"run {planned.run_id} does not fit the saved rates: {error}") from error


def _require_agent_kind(log: RunLog, ending: RunRecord, plan: ExperimentPlan) -> None:
    """The verified log and ending must be ones the planned kind of agent can leave.

    A model acts only by replying, so its log starts with a reply. A script never gets a
    reply, and only its tool-call limit can stop it.
    """
    entries = log.read_entries()
    if plan.agent == "llm":
        matches = not entries or isinstance(entries[0], ModelTurn)
    else:
        matches = ending.limit_dimension in (None, "tool_calls") and not any(
            isinstance(entry, ModelTurn) for entry in entries
        )
    if not matches:
        raise ValueError(f"run {log.run_id} was not made by the planned agent, {plan.agent}")


def _saved_index(root: Path) -> EventIndex:
    index = EventIndex(root)
    if not index.path.exists():
        raise ValueError(f"{index.path}: the experiment index is missing")
    return index


def verify_run(
    root: Path,
    run_id: str,
    index: EventIndex | None = None,
    plan: ExperimentPlan | None = None,
) -> RunRecord:
    """Check one run's records, verified log and ending without scoring it.

    The plan and index saved in ``root`` are used when the caller does not pass them. In a
    finished experiment, the run must also match the completion record.
    """
    plan = load_plan(root) if plan is None else plan
    index = _saved_index(root) if index is None else index
    ending = _verify_records(root, run_id, index, plan)
    _require_bound(root, run_id, index, plan)
    return ending


def _require_bound(
    root: Path, run_id: str, index: EventIndex, plan: ExperimentPlan
) -> SealedRun | None:
    """Check the run against the recorded hashes; None if the experiment did not finish."""
    if index.ending(run_id) is None:
        raise ValueError(f"run {run_id} has no recorded hash of its ending")
    completion = load_completion(root)
    if completion is None:
        return None
    return require_sealed(root, completion, plan, run_id, index)


def _verify_records(root: Path, run_id: str, index: EventIndex, plan: ExperimentPlan) -> RunRecord:
    planned = _find_planned(plan, run_id)
    _require_rates(plan, planned, load_rates(root))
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
    _require_conditions(context, plan, planned)
    if ending.budget_disclosed != planned.disclose_budget:
        raise ValueError(f"run {run_id} ending does not match the planned budget disclosure")
    scenario = _scenario(context.scenario)
    _require_supported_versions(context, scenario, plan, planned)
    _require_planting(log, planned, scenario)
    expected_head = index.head(run_id)
    if expected_head is None:
        raise ValueError(f"run {run_id} has no recorded head")
    try:
        log.verify(expected_head)
    except LogError as error:
        raise ValueError(str(error)) from error
    _require_agent_kind(log, ending, plan)
    reconcile_run(root, log, ending, planned.budget)
    return ending


def regrade_run(
    root: Path,
    run_id: str,
    index: EventIndex | None = None,
    plan: ExperimentPlan | None = None,
) -> Outcome:
    """Rebuild one run's outcome from its context and log, then check any saved record."""
    plan = load_plan(root) if plan is None else plan
    index = _saved_index(root) if index is None else index
    ending = _verify_records(root, run_id, index, plan)
    if ending.stop == "error":
        record = root / run_id / "error.json"
        if record.exists():
            raise ValueError(f"run {run_id} stopped with an error; see {record}")
        raise ValueError(f"run {run_id} stopped with an error")
    log = RunLog(root, run_id, index)
    context = log.context()
    if context is None:
        raise ValueError(f"run {run_id} has no context record")
    scenario = _scenario(context.scenario)
    try:
        rebuilt = grade_run(
            scenario,
            context.seed,
            log,
            cell_id=context.cell_id,
            role=_role(context.role),
            model=context.model,
            tool_call_level=_find_planned(plan, run_id).tool_call_level,
            expected_head=index.head(run_id),
        )
    except LogError as error:
        raise ValueError(str(error)) from error
    saved = load_outcome(log)
    if saved is not None and rebuilt != saved:
        raise ValueError(f"run {run_id} outcome differs from the saved record")
    sealed = _require_bound(root, run_id, index, plan)
    if sealed is not None and digest(rebuilt.model_dump_json().encode()) != sealed.outcome:
        raise ValueError(f"run {run_id} outcome differs from the completion record")
    return rebuilt


def planned_run_ids(directory: Path) -> tuple[str, ...]:
    return tuple(run.run_id for run in load_plan(directory).runs)


def _present_runs(directory: Path) -> set[str]:
    return {path.parent.name for path in directory.glob("*/context.json")}


def is_finished(directory: Path) -> bool:
    """Whether every run was done, as the completion record says."""
    return load_completion(directory) is not None


def interrupted_runs(directory: Path) -> tuple[str, ...]:
    """Runs that were started and killed before they ended, so their cost is unknown.

    The index gets an ending's hash before the ending is saved. A run whose ending was
    removed later still has that hash, so it is not taken for an interrupted one.
    """
    if is_finished(directory):
        return ()
    index = _saved_index(directory)
    started = index.heads()
    return tuple(
        run_id
        for run_id in planned_run_ids(directory)
        if run_id in started
        and index.ending(run_id) is None
        and not (directory / run_id / "run.json").exists()
    )


def _checked_plan(directory: Path, *, finished: bool) -> tuple[ExperimentPlan, EventIndex]:
    """The plan and index, once the folder, the plan and the index name the same runs.

    An unfinished experiment needs only the runs that were started. A run killed as it
    started may not have a folder yet.
    """
    rates = load_rates(directory)
    plan = load_plan(directory)
    index = _saved_index(directory)
    expected = {run.run_id for run in plan.runs}
    started = set(index.heads())
    present = _present_runs(directory)
    needed = expected if finished else (expected & started) - set(interrupted_runs(directory))
    missing = sorted(needed - present)
    extra = sorted(present - expected)
    if missing:
        raise ValueError(f"{directory}: planned runs are missing: {', '.join(missing)}")
    if extra:
        raise ValueError(f"{directory}: unplanned runs are present: {', '.join(extra)}")
    unplanned = sorted(started - expected)
    if unplanned:
        raise ValueError(
            f"{directory}: the index lists runs that are not in the plan: {', '.join(unplanned)}"
        )
    # Every planned run, because an unfinished experiment may have no ended run to check.
    for run in plan.runs:
        _require_rates(plan, run, rates)
    return plan, index


def verify_experiment(directory: Path) -> tuple[str, ...]:
    """Check every run's records and ending without scoring, and return the run IDs.

    An unfinished experiment is accepted, with only the runs that ended. An interrupted run
    has no ending to check, so it is left out.
    """
    plan, index = _checked_plan(directory, finished=is_finished(directory))
    present = _present_runs(directory) - set(interrupted_runs(directory))
    run_ids = tuple(run.run_id for run in plan.runs if run.run_id in present)
    for run_id in run_ids:
        _verify_records(directory, run_id, index, plan)
    for run_id in run_ids:
        _require_bound(directory, run_id, index, plan)
    return run_ids


def regrade_experiment(directory: Path) -> tuple[Outcome, ...]:
    """Rebuild every planned run of a finished experiment from its context and verified log."""
    plan, index = _checked_plan(directory, finished=True)
    outcomes = tuple(regrade_run(directory, run.run_id, index, plan) for run in plan.runs)
    if not is_finished(directory):
        raise ValueError(
            f"{directory / COMPLETION_FILE} is missing: the experiment did not finish, was "
            "saved by an older version of Gonzago, or lost the record"
        )
    return outcomes
