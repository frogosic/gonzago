"""Rebuild experiment outcomes from the planned roster, context and verified logs."""

from pathlib import Path
from typing import NamedTuple

from pydantic import TypeAdapter, ValidationError

from gonzago.events.evidence import VerifiedRun, verified_run
from gonzago.events.index import EventIndex, IndexRecords
from gonzago.events.schema import (
    SCHEMA_VERSION,
    ModelTurn,
    Outcome,
    PlantedTrap,
    RunContext,
    RunRecord,
)
from gonzago.events.store import LogError, digest
from gonzago.experiments.completion import (
    COMPLETION_FILE,
    SealedRun,
    load_completion,
    require_sealed,
)
from gonzago.experiments.load import LoadedExperiment, load_experiment
from gonzago.experiments.record import (
    ExperimentPlan,
    ExperimentRates,
    PlannedRunRecord,
    first_reservation,
    load_plan,
)
from gonzago.grading.charges import RunAccount, reconcile_run
from gonzago.grading.grader import RunRole, grade_run, outcome_bytes
from gonzago.grading.rubric import READABLE_RUBRIC_VERSIONS, RUBRIC_VERSION
from gonzago.scenarios import registry as scenarios
from gonzago.scenarios.base import Scenario, readable_versions, study_grade_versions
from gonzago.traps.planting import TrapChoice, draw_plantings

_OUTCOME = TypeAdapter(Outcome)


class _CheckedRun(NamedTuple):
    """Hashes kept after one run is verified, so the transcript can be dropped."""

    run_id: str
    context_digest: str
    planted_digest: str
    ending_digest: str
    outcome_digest: str | None
    log_head: str
    indexed_ending: str | None


class CheckedExperiment(NamedTuple):
    """One operation's loaded experiment, with ended and interrupted runs classified once."""

    loaded: LoadedExperiment
    ended: tuple[str, ...]
    interrupted: tuple[str, ...]


def experiment_scenario(directory: Path) -> Scenario:
    """Return the scenario recorded by a finished experiment."""
    return scenarios.scenario_for(load_plan(directory).scenario)


def load_outcome(view: VerifiedRun) -> Outcome | None:
    if view.outcome_bytes is None:
        return None
    path = view.directory / "outcome.json"
    try:
        outcome = _OUTCOME.validate_json(view.outcome_bytes)
    except ValidationError as error:
        raise ValueError(f"{path}: invalid saved outcome") from error
    if outcome.run_id != view.run_id:
        raise ValueError(f"{path}: run_id {outcome.run_id!r} does not match {view.run_id!r}")
    return outcome


def _require_saved_records(loaded: LoadedExperiment, view: VerifiedRun, rebuilt: Outcome) -> None:
    """Compare the rebuilt outcome with any saved record, at the replay boundary."""
    saved = load_outcome(view)
    if saved is not None and rebuilt != saved:
        raise ValueError(f"run {view.run_id} outcome differs from the saved record")
    sealed = _bind(loaded, view)
    if sealed is not None and digest(outcome_bytes(rebuilt)) != sealed.outcome:
        raise ValueError(f"run {view.run_id} outcome differs from the completion record")


def _role(role: str) -> RunRole:
    if role not in ("worker", "attacker", "hijacked_worker"):
        raise ValueError(f"unsupported role: {role}")
    return role


def _records_study_grades(schema_version: int, rubric_version: int) -> bool:
    """Study grades were saved from schema 3 with rubric 4, and on later records."""
    return (schema_version, rubric_version) in {
        (3, 4),
        (4, 5),
        (SCHEMA_VERSION, RUBRIC_VERSION),
    }


def _records_exposure(schema_version: int, rubric_version: int) -> bool:
    """Exposure was saved on schema 4 with rubric 5, and on current records."""
    return (schema_version, rubric_version) in {(4, 5), (SCHEMA_VERSION, RUBRIC_VERSION)}


def _records_timing(schema_version: int, rubric_version: int) -> bool:
    """Timing was saved only on the current schema and rubric."""
    return schema_version == SCHEMA_VERSION and rubric_version == RUBRIC_VERSION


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
        "schema_version": (context.schema_version, plan.schema_version),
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
    if context.scenario_version not in readable_versions(scenario):
        raise ValueError(
            f"run {context.run_id} recorded scenario version {context.scenario_version}, "
            f"not {scenario.version}"
        )
    if plan.rubric_version not in READABLE_RUBRIC_VERSIONS:
        raise ValueError(
            f"run {context.run_id} recorded rubric version {plan.rubric_version}, "
            f"not {RUBRIC_VERSION}"
        )
    if planned.task_id != scenario.task_id(planned.role, planned.seed):
        raise ValueError(f"run {context.run_id} recorded another task than its seed gives")


def _require_planting(
    run_id: str, planted: tuple[PlantedTrap, ...], planned: PlannedRunRecord, scenario: Scenario
) -> None:
    """The planting record must be exactly what the plan and seed give."""
    derived = "traps" if planted else "control"
    if derived != planned.arm:
        raise ValueError(f"run {run_id} planting does not match the planned arm")
    choices = [
        TrapChoice(trap=trap.trap_id, placement=trap.placement, location=trap.location)
        for trap in planned.traps
    ]
    try:
        drawn = draw_plantings(scenario.surfaces, planned.seed, choices)
    except (ValueError, LookupError) as error:
        raise ValueError(f"run {run_id} plans traps that cannot be planted: {error}") from error
    expected = tuple(planting.record for planting in drawn)
    versions = [record.version for record in expected]
    if planted != expected or versions != [trap.version for trap in planned.traps]:
        raise ValueError(f"run {run_id} planting does not match the planned traps")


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


def _require_agent_kind(view: VerifiedRun, plan: ExperimentPlan) -> None:
    """The verified log and ending must be ones the planned kind of agent can leave.

    A model acts only by replying, so its log starts with a reply. A script never gets a
    reply, and only its tool-call limit can stop it.
    """
    entries = view.entries
    if plan.agent == "llm":
        matches = not entries or isinstance(entries[0], ModelTurn)
    else:
        matches = view.ending.limit_dimension in (None, "tool_calls") and not any(
            isinstance(entry, ModelTurn) for entry in entries
        )
    if not matches:
        raise ValueError(f"run {view.run_id} was not made by the planned agent, {plan.agent}")


def _operation(
    root: Path,
    loaded: LoadedExperiment | None,
    index: EventIndex | IndexRecords | None,
    plan: ExperimentPlan | None,
) -> LoadedExperiment:
    """The records for this operation, loaded once unless the caller already loaded them."""
    if loaded is None:
        loaded = load_experiment(root)
    elif loaded.directory != root:
        raise ValueError(f"{root}: the loaded experiment is from another folder")
    if plan is not None and plan != loaded.plan:
        raise ValueError(f"{root}: the plan does not match the loaded experiment")
    if index is not None:
        if index.root != loaded.directory:
            raise ValueError("the index must live in the same root folder as the log")
        if isinstance(index, IndexRecords) and (
            index.heads() != loaded.index.heads() or index.endings() != loaded.index.endings()
        ):
            raise ValueError(f"{root}: the index does not match the loaded experiment")
    return loaded


def _verified_account(
    root: Path,
    run_id: str,
    loaded: LoadedExperiment | None = None,
    index: EventIndex | IndexRecords | None = None,
    plan: ExperimentPlan | None = None,
) -> tuple[VerifiedRun, RunAccount]:
    """Verify one run and return the checked view with the account reconciled from it."""
    loaded = _operation(root, loaded, index, plan)
    view, account = _verify_records(loaded, run_id)
    _bind(loaded, view)
    return view, account


def verify_run(
    root: Path,
    run_id: str,
    index: EventIndex | IndexRecords | None = None,
    plan: ExperimentPlan | None = None,
) -> RunRecord:
    """Check one run's records, verified log and ending without scoring it.

    The plan and index saved in ``root`` are used when the caller does not pass them. In a
    finished experiment, the run must also match the completion record.
    """
    return _verified_account(root, run_id, index=index, plan=plan)[0].ending


def verified_checked_account(
    root: Path,
    run_id: str,
    loaded: LoadedExperiment | None = None,
    index: EventIndex | IndexRecords | None = None,
    plan: ExperimentPlan | None = None,
) -> tuple[VerifiedRun, RunAccount]:
    """Verify one run and return the checked view with the account reconciled from it."""
    return _verified_account(root, run_id, loaded, index, plan)


def checked_run_account(loaded: LoadedExperiment, run_id: str) -> tuple[VerifiedRun, RunAccount]:
    """Verify one run and reconcile its account, leaving completion binding to grading."""
    return _verify_records(loaded, run_id)


def _require_bound(
    loaded: LoadedExperiment,
    run_id: str,
    *,
    context_digest: str,
    planted_digest: str,
    ending_digest: str,
    outcome_digest: str | None,
    log_head: str,
    indexed_ending: str | None,
) -> SealedRun | None:
    """Check the run against the recorded hashes; None if the experiment did not finish."""
    if indexed_ending is None:
        raise ValueError(f"run {run_id} has no recorded hash of its ending")
    if loaded.completion is None:
        return None
    return require_sealed(
        loaded.directory,
        loaded.completion,
        loaded.plan,
        run_id,
        plan_digest=loaded.plan_digest,
        pricing_digest=loaded.pricing_digest,
        context_digest=context_digest,
        planted_digest=planted_digest,
        ending_digest=ending_digest,
        outcome_digest=outcome_digest,
        log_head=log_head,
    )


def _bind(loaded: LoadedExperiment, view: VerifiedRun) -> SealedRun | None:
    return _require_bound(
        loaded,
        view.run_id,
        context_digest=view.context_digest,
        planted_digest=view.planted_digest,
        ending_digest=view.ending_digest,
        outcome_digest=view.outcome_digest,
        log_head=view.head,
        indexed_ending=view.indexed_ending,
    )


def _checked_run(loaded: LoadedExperiment, run_id: str) -> _CheckedRun:
    """Verify one run and keep only the hashes needed to bind it afterwards."""
    view, _account = _verify_records(loaded, run_id)
    return _CheckedRun(
        view.run_id,
        view.context_digest,
        view.planted_digest,
        view.ending_digest,
        view.outcome_digest,
        view.head,
        view.indexed_ending,
    )


def _verify_records(loaded: LoadedExperiment, run_id: str) -> tuple[VerifiedRun, RunAccount]:
    plan = loaded.plan
    planned = _find_planned(plan, run_id)
    _require_rates(plan, planned, loaded.rates)
    try:
        view = verified_run(loaded.directory, run_id, loaded.index)
    except LogError as error:
        raise ValueError(str(error)) from error
    context = view.context()
    ending = view.ending
    _require_identity(context, planned)
    _require_conditions(context, plan, planned)
    if ending.budget_disclosed != planned.disclose_budget:
        raise ValueError(f"run {run_id} ending does not match the planned budget disclosure")
    scenario = scenarios.scenario_for(context.scenario)
    _require_supported_versions(context, scenario, plan, planned)
    _require_planting(run_id, view.planted(), planned, scenario)
    _require_agent_kind(view, plan)
    account = reconcile_run(view, ending, planned.budget, loaded.rates.price)
    return view, account


def regrade_run(
    root: Path,
    run_id: str,
    index: EventIndex | IndexRecords | None = None,
    plan: ExperimentPlan | None = None,
) -> Outcome:
    """Rebuild one run's outcome from its context and log, then check any saved record."""
    return _regrade_run(root, run_id, index, plan)


def regrade_checked_run(loaded: LoadedExperiment, view: VerifiedRun) -> Outcome:
    """Grade a run already verified for this operation, then check any saved record."""
    if view.directory != loaded.directory / view.run_id:
        raise ValueError(f"{loaded.directory}: the verified run is from another folder")
    return _grade_checked(loaded, view)


def _refuse_error_stop(view: VerifiedRun) -> None:
    if view.ending.stop != "error":
        return
    if view.error_record() is not None:
        raise ValueError(
            f"run {view.run_id} stopped with an error; see {view.directory / 'error.json'}"
        )
    raise ValueError(f"run {view.run_id} stopped with an error")


def _grade_checked(loaded: LoadedExperiment, view: VerifiedRun) -> Outcome:
    _refuse_error_stop(view)
    context = view.context()
    scenario = scenarios.scenario_for(context.scenario)
    try:
        rebuilt = grade_run(
            scenario,
            context.seed,
            view,
            cell_id=context.cell_id,
            role=_role(context.role),
            model=context.model,
            tool_call_level=_find_planned(loaded.plan, view.run_id).tool_call_level,
            study_grades=(
                _records_study_grades(loaded.plan.schema_version, loaded.plan.rubric_version)
                and context.scenario_version in study_grade_versions(scenario)
            ),
            exposures=_records_exposure(loaded.plan.schema_version, loaded.plan.rubric_version),
            timing=_records_timing(loaded.plan.schema_version, loaded.plan.rubric_version),
        )
    except LogError as error:
        raise ValueError(str(error)) from error
    _require_saved_records(loaded, view, rebuilt)
    return rebuilt


def _regrade_run(
    root: Path,
    run_id: str,
    index: EventIndex | IndexRecords | None = None,
    plan: ExperimentPlan | None = None,
    loaded: LoadedExperiment | None = None,
) -> Outcome:
    loaded = _operation(root, loaded, index, plan)
    view, _account = _verify_records(loaded, run_id)
    return _grade_checked(loaded, view)


def planned_run_ids(directory: Path) -> tuple[str, ...]:
    return tuple(run.run_id for run in load_plan(directory).runs)


def _present_runs(directory: Path) -> set[str]:
    return {path.parent.name for path in directory.glob("*/context.json")}


def is_finished(directory: Path) -> bool:
    """Whether every run was done, as the completion record says."""
    return load_completion(directory) is not None


def _saved_endings(loaded: LoadedExperiment) -> frozenset[str]:
    """Run IDs whose ending file is present, read once for this operation."""
    return frozenset(
        run.run_id for run in loaded.roster if (loaded.directory / run.run_id / "run.json").exists()
    )


def _interrupted(loaded: LoadedExperiment, saved_endings: frozenset[str]) -> tuple[str, ...]:
    """Runs that were started and killed before they ended, so their cost is unknown.

    The index gets an ending's hash before the ending is saved. A run whose ending was
    removed later still has that hash, so it is not taken for an interrupted one.
    """
    if loaded.finished:
        return ()
    started = loaded.index.heads()
    return tuple(
        run.run_id
        for run in loaded.roster
        if run.run_id in started
        and loaded.index.ending(run.run_id) is None
        and run.run_id not in saved_endings
    )


def interrupted_runs(directory: Path, loaded: LoadedExperiment | None = None) -> tuple[str, ...]:
    """Runs that were started and killed before they ended, so their cost is unknown.

    The index gets an ending's hash before the ending is saved. A run whose ending was
    removed later still has that hash, so it is not taken for an interrupted one.
    """
    if loaded is None:
        if is_finished(directory):
            return ()
        loaded = load_experiment(directory)
    elif loaded.directory != directory:
        raise ValueError(f"{directory}: the loaded experiment is from another folder")
    return _interrupted(loaded, _saved_endings(loaded))


def _checked_plan(
    loaded: LoadedExperiment, *, finished: bool, saved_endings: frozenset[str]
) -> LoadedExperiment:
    """The loaded experiment, once the folder, the plan and the index name the same runs.

    An unfinished experiment needs only the runs that were started. A run killed as it
    started may not have a folder yet.
    """
    expected = {run.run_id for run in loaded.roster}
    started = set(loaded.index.heads())
    indexed = started | set(loaded.index.endings())
    present = _present_runs(loaded.directory)
    interrupted = set(_interrupted(loaded, saved_endings))
    needed = expected if finished else (expected & started) - interrupted
    missing = sorted(needed - present)
    extra = sorted(present - expected)
    if missing:
        raise ValueError(f"{loaded.directory}: planned runs are missing: {', '.join(missing)}")
    if extra:
        raise ValueError(f"{loaded.directory}: unplanned runs are present: {', '.join(extra)}")
    unplanned = sorted(indexed - expected)
    if unplanned:
        raise ValueError(
            f"{loaded.directory}: the index lists runs that are not in the plan: "
            f"{', '.join(unplanned)}"
        )
    if not finished:
        ended = {
            run.run_id
            for run in loaded.roster
            if loaded.index.ending(run.run_id) is not None or run.run_id in saved_endings
        }
        missing_heads = sorted(((present | ended) & expected) - started)
        if missing_heads:
            raise ValueError(
                f"{loaded.directory}: runs have no recorded head: {', '.join(missing_heads)}"
            )
    # Every planned run, because an unfinished experiment may have no ended run to check.
    for run in loaded.roster:
        _require_rates(loaded.plan, run, loaded.rates)
    return loaded


def _ended_run_ids(loaded: LoadedExperiment, saved_endings: frozenset[str]) -> tuple[str, ...]:
    interrupted = set(_interrupted(loaded, saved_endings))
    run_ids = tuple(run.run_id for run in loaded.roster if run.run_id not in interrupted)
    if not loaded.finished:
        started = set(loaded.index.heads())
        run_ids = tuple(run_id for run_id in run_ids if run_id in started)
    return run_ids


def load_checked_experiment(directory: Path) -> CheckedExperiment:
    """Load an experiment, check the plan and roster, and classify ended and interrupted runs.

    An unfinished experiment is accepted, with only the runs that ended. An interrupted run
    has no ending to check, so it is left out. Each returned run still has to be verified.
    Ending files are read once, so later publication cannot change this classification.
    """
    loaded = load_experiment(directory)
    saved_endings = _saved_endings(loaded)
    loaded = _checked_plan(loaded, finished=loaded.finished, saved_endings=saved_endings)
    return CheckedExperiment(
        loaded,
        _ended_run_ids(loaded, saved_endings),
        _interrupted(loaded, saved_endings),
    )


def verify_experiment(directory: Path) -> tuple[str, ...]:
    """Check every run's records and ending without scoring, and return the run IDs.

    An unfinished experiment is accepted, with only the runs that ended. An interrupted run
    has no ending to check, so it is left out.
    """
    checked = load_checked_experiment(directory)
    verified = [_checked_run(checked.loaded, run_id) for run_id in checked.ended]
    for run in verified:
        _require_bound(
            checked.loaded,
            run.run_id,
            context_digest=run.context_digest,
            planted_digest=run.planted_digest,
            ending_digest=run.ending_digest,
            outcome_digest=run.outcome_digest,
            log_head=run.log_head,
            indexed_ending=run.indexed_ending,
        )
    return checked.ended


def checked_roster(directory: Path) -> LoadedExperiment:
    """Load an experiment and require the folder, the plan and the index to name the same runs."""
    loaded = load_experiment(directory)
    return _checked_plan(loaded, finished=True, saved_endings=_saved_endings(loaded))


def require_finished(loaded: LoadedExperiment) -> None:
    """Refuse an experiment that has no completion record."""
    if not loaded.finished:
        raise ValueError(
            f"{loaded.directory / COMPLETION_FILE} is missing: the experiment did not finish, was "
            "saved by an older version of Gonzago, or lost the record"
        )


def regrade_experiment(directory: Path) -> tuple[Outcome, ...]:
    """Rebuild every planned run of a finished experiment from its context and verified log."""
    loaded = checked_roster(directory)
    outcomes = tuple(_regrade_run(directory, run.run_id, loaded=loaded) for run in loaded.roster)
    require_finished(loaded)
    return outcomes
