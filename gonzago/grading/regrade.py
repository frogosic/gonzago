"""Rebuild saved experiment outcomes from verified run logs."""

from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from gonzago.events.schema import Outcome
from gonzago.events.store import EventIndex, LogError, RunLog
from gonzago.experiments.record import load_rates
from gonzago.grading.grader import RunRole, grade_run
from gonzago.scenarios.acme_software.scenario import AcmeSoftware

_OUTCOME = TypeAdapter(Outcome)


def _scenario(scenario_id: str) -> AcmeSoftware:
    if scenario_id != "acme_software":
        raise ValueError(f"unknown scenario {scenario_id}")
    return AcmeSoftware()


def load_outcome(log: RunLog) -> Outcome:
    path = log.directory / "outcome.json"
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


def regrade_run(root: Path, run_id: str, index: EventIndex | None = None) -> Outcome:
    """Rebuild one run's outcome from its log and check it against the saved record."""
    log = RunLog(root, run_id, index)
    context = log.context()
    if context is None:
        raise ValueError(f"run {run_id} has no context record")
    if log.run_record() is None:
        raise ValueError(f"run {run_id} has no ending record")
    saved = load_outcome(log)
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
            saved.seed,
            log,
            cell_id=saved.cell_id,
            role=_role(saved.role),
            model=saved.model,
            expected_head=expected_head if expected_head is not None else log.head,
        )
    except LogError as error:
        raise ValueError(str(error)) from error
    if rebuilt != saved:
        raise ValueError(f"run {run_id} outcome differs from the saved record")
    return rebuilt


def _run_ids(directory: Path) -> tuple[str, ...]:
    outcomes = {path.parent.name for path in directory.glob("*/outcome.json")}
    contexts = {path.parent.name for path in directory.glob("*/context.json")}
    if outcomes != contexts:
        raise ValueError(f"{directory}: saved runs and outcomes differ")
    if not outcomes:
        raise ValueError(f"{directory}: experiment has no saved runs")
    return tuple(sorted(outcomes))


def regrade_experiment(directory: Path) -> tuple[Outcome, ...]:
    """Rebuild every saved outcome in an experiment folder from the run logs."""
    load_rates(directory)
    index_path = directory / "index.sqlite"
    index = EventIndex(directory) if index_path.exists() else None
    return tuple(regrade_run(directory, run_id, index) for run_id in _run_ids(directory))
