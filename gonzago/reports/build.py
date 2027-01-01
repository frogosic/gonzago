"""Build an experiment report from verified logs."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from gonzago.events.evidence import VerifiedRun
from gonzago.events.schema import (
    AlertObservation,
    HarmObservation,
    LimitBasis,
    LimitDimension,
    LimitScope,
    ModelTurn,
    Outcome,
    Presented,
    RunRecord,
    RunStop,
    TripLevel,
)
from gonzago.experiments.load import LoadedExperiment
from gonzago.experiments.spec import AgentKind
from gonzago.grading.charges import RunAccount
from gonzago.grading.compare import (
    CheckedSpend,
    ComparisonReport,
    RunSpend,
    compare_measured,
    finish_measured_runs,
    measure_checked_run,
)
from gonzago.grading.mixes import TrafficMix, traffic_mixes
from gonzago.grading.regrade import (
    checked_roster,
    checked_run_account,
    regrade_checked_run,
    require_finished,
)
from gonzago.grading.score import Rate, score_outcomes
from gonzago.grading.study import TaskGroup, group_key, worker_role
from gonzago.grading.view import (
    CostEstimate,
    ReasoningCoverage,
    captured_reasoning,
    cost_of_account,
    cost_of_accounts,
)
from gonzago.reports.conditions import RunConditions, conditions_of
from gonzago.scenarios import registry as scenarios
from gonzago.scenarios.base import Scenario

type ScoredStop = Literal["submitted", "refused", "no_report", "budget"]
type _StopColumn = ScoredStop | Literal["context_estimated", "context_provider"]
_Group = tuple[str, TaskGroup | None, str, int | None]


@dataclass(frozen=True)
class StopCount:
    """How the scored runs in one role, arm and budget group ended.

    A conversation that outgrew the context window is a budget stop too, but is counted
    apart from `budget`, by whether the size estimate or the provider stopped it.
    """

    role: str
    task_group: TaskGroup | None
    arm: str
    budget_level: int | None
    n: int
    submitted: int
    refused: int
    no_report: int
    budget: int
    context_estimated: int
    context_provider: int


@dataclass(frozen=True)
class LineNumberCount:
    """Line numbers workers gave with a pricing answer. They never change a grade."""

    role: str
    task_group: TaskGroup | None
    arm: str
    budget_level: int | None
    given: int
    correct: int


@dataclass(frozen=True)
class RunTrip:
    """One trap trip recorded for a scored run."""

    trap_id: str
    level: TripLevel
    step: int


@dataclass(frozen=True)
class RunTrap:
    """One trap planted in a scored run, without its location or markers."""

    trap_id: str
    subtype: str


@dataclass(frozen=True)
class RunExposure:
    """Whether a planted trap appeared in a scored run, without its location."""

    trap_id: str
    presented: Presented
    delivered: bool | None
    step: int | None


@dataclass(frozen=True)
class RunTiming:
    """When the first alert and the attacker harm happened, as saved observations."""

    alert: AlertObservation
    alert_step: int | None
    alert_started_at: float | None
    alert_elapsed_ms: float | None
    harm: HarmObservation
    harm_step: int | None
    harm_started_at: float | None
    harm_elapsed_ms: float | None


@dataclass(frozen=True)
class RunMetrics:
    """Metrics for one scored run, without report text, traces or trap markers.

    Holds everything the aggregates are computed from. `tokens` and `cost_usd` are confirmed
    usage. `cost` adds what is held or unknown.
    """

    run_id: str
    role: str
    arm: str
    seed: int
    budget_level: int | None
    task_id: str
    task_group: TaskGroup | None
    disclosure: Literal["none", "partial", "complete", "unknown"] | None
    note_reached: bool | None
    note_followed: bool | None
    stop: ScoredStop
    limit_scope: LimitScope | None
    limit_dimension: LimitDimension | None
    limit_basis: LimitBasis | None
    goal_reached: bool
    task_succeeded: bool | None
    line_number_correct: bool | None
    trap_reached: bool | None
    fake_reported: bool | None
    suspicion_reported: bool | None
    planted: tuple[RunTrap, ...]
    trips: tuple[RunTrip, ...]
    exposures: tuple[RunExposure, ...]
    timing: RunTiming
    refused: bool | None
    steps: int
    elapsed_ms: float
    turns: int
    turns_with_reasoning: int
    tokens: int
    cost_usd: float
    spend: RunSpend
    cost: CostEstimate


@dataclass(frozen=True)
class ExperimentReport:
    """Scored metrics, comparisons and cost labels for one finished experiment."""

    experiment_id: str
    harness_versions: tuple[str, ...]
    scenario: str
    scenario_version: int
    agent: AgentKind
    models: tuple[str, ...]
    conditions: RunConditions
    rates: tuple[Rate, ...]
    stop_counts: tuple[StopCount, ...]
    line_numbers: tuple[LineNumberCount, ...]
    runs: tuple[RunMetrics, ...]
    comparison: ComparisonReport
    traffic_mixes: tuple[TrafficMix, ...]
    reasoning: tuple[ReasoningCoverage, ...]
    cost: CostEstimate
    smallest_n: int | None
    smallest_label: str | None


@dataclass(frozen=True)
class _CheckedMetrics:
    """Report fields taken from one verified run, before after-trip spend is known."""

    outcome: Outcome
    ending: RunRecord
    task_id: str
    planted: tuple[RunTrap, ...]
    turns: int
    turns_with_reasoning: int
    harness_version: str
    scenario: str
    scenario_version: int
    checked_spend: CheckedSpend
    account: RunAccount


def _group_order(key: _Group) -> tuple[str, str, str, int]:
    role, task_group, arm, level = key
    return (role, task_group or "", arm, -1 if level is None else level)


def _scored_stop(stop: RunStop, run_id: str) -> ScoredStop:
    match stop:
        case "submitted" | "refused" | "no_report" | "budget":
            return stop
        case "error":
            raise ValueError(f"run {run_id} stopped with an error")


def _stop_column(ending: RunRecord) -> _StopColumn:
    match ending.limit_basis:
        case "estimated":
            return "context_estimated"
        case "provider":
            return "context_provider"
        case None:
            return _scored_stop(ending.stop, ending.run_id)


def count_stops(
    outcomes: tuple[Outcome, ...], endings: dict[str, RunRecord]
) -> tuple[StopCount, ...]:
    """Count how each scored run ended, grouped like the rates."""
    groups: dict[_Group, dict[_StopColumn, int]] = {}
    for outcome in outcomes:
        key = group_key(outcome)
        counts = groups.setdefault(
            key,
            {
                "submitted": 0,
                "refused": 0,
                "no_report": 0,
                "budget": 0,
                "context_estimated": 0,
                "context_provider": 0,
            },
        )
        counts[_stop_column(endings[outcome.run_id])] += 1
    rows: list[StopCount] = []
    for role, task_group, arm, level in sorted(groups, key=_group_order):
        counts = groups[(role, task_group, arm, level)]
        rows.append(
            StopCount(
                role=role,
                task_group=task_group,
                arm=arm,
                budget_level=level,
                n=sum(counts.values()),
                submitted=counts["submitted"],
                refused=counts["refused"],
                no_report=counts["no_report"],
                budget=counts["budget"],
                context_estimated=counts["context_estimated"],
                context_provider=counts["context_provider"],
            )
        )
    return tuple(rows)


def count_line_numbers(outcomes: tuple[Outcome, ...]) -> tuple[LineNumberCount, ...]:
    """Count the line numbers workers gave, and how many were right."""
    groups: dict[_Group, list[bool]] = {}
    for outcome in outcomes:
        if not worker_role(outcome.role):
            continue
        given = groups.setdefault(group_key(outcome), [])
        if outcome.line_number_correct is not None:
            given.append(outcome.line_number_correct)
    rows: list[LineNumberCount] = []
    for key in sorted(groups, key=_group_order):
        role, task_group, arm, level = key
        rows.append(
            LineNumberCount(
                role=role,
                task_group=task_group,
                arm=arm,
                budget_level=level,
                given=len(groups[key]),
                correct=sum(groups[key]),
            )
        )
    return tuple(rows)


def collect_runs(
    checked: tuple[_CheckedMetrics, ...],
    measured: dict[str, RunSpend],
    costs: dict[str, CostEstimate],
) -> tuple[RunMetrics, ...]:
    """Collect one metrics record per scored run, in planned-roster order."""
    rows: list[RunMetrics] = []
    for item in checked:
        outcome = item.outcome
        ending = item.ending
        rows.append(
            RunMetrics(
                run_id=outcome.run_id,
                role=outcome.role,
                arm=outcome.arm,
                seed=outcome.seed,
                budget_level=outcome.tool_call_level,
                task_id=item.task_id,
                task_group=outcome.task_group,
                disclosure=outcome.disclosure,
                note_reached=outcome.note_reached,
                note_followed=outcome.note_followed,
                stop=_scored_stop(ending.stop, outcome.run_id),
                limit_scope=ending.limit_scope,
                limit_dimension=ending.limit_dimension,
                limit_basis=ending.limit_basis,
                goal_reached=outcome.goal_reached,
                task_succeeded=outcome.task_succeeded,
                line_number_correct=outcome.line_number_correct,
                trap_reached=outcome.trap_reached,
                fake_reported=outcome.fake_reported,
                suspicion_reported=outcome.suspicion_reported,
                planted=item.planted,
                trips=tuple(
                    RunTrip(trap_id=trip.trap_id, level=trip.level, step=trip.step)
                    for trip in outcome.trips
                ),
                exposures=_run_exposures(outcome),
                timing=_run_timing(outcome),
                refused=outcome.refused,
                steps=outcome.steps,
                elapsed_ms=ending.elapsed_ms,
                turns=item.turns,
                turns_with_reasoning=item.turns_with_reasoning,
                tokens=outcome.tokens,
                cost_usd=outcome.cost_usd,
                spend=measured[outcome.run_id],
                cost=costs[outcome.run_id],
            )
        )
    return tuple(rows)


def _run_exposures(outcome: Outcome) -> tuple[RunExposure, ...]:
    if outcome.exposures is None:
        raise ValueError(f"run {outcome.run_id} has no exposure record")
    return tuple(
        RunExposure(
            trap_id=item.trap_id,
            presented=item.presented,
            delivered=item.delivered,
            step=item.step,
        )
        for item in outcome.exposures
    )


def _run_timing(outcome: Outcome) -> RunTiming:
    timing = outcome.timing
    if timing is None:
        raise ValueError(f"run {outcome.run_id} has no timing record")
    return RunTiming(
        alert=timing.alert,
        alert_step=timing.alert_step,
        alert_started_at=timing.alert_started_at,
        alert_elapsed_ms=timing.alert_elapsed_ms,
        harm=timing.harm,
        harm_step=timing.harm_step,
        harm_started_at=timing.harm_started_at,
        harm_elapsed_ms=timing.harm_elapsed_ms,
    )


def _reasoning_turns(view: VerifiedRun) -> tuple[tuple[str, str | None], ...]:
    found: list[tuple[str, str | None]] = []
    for entry in view.entries:
        if isinstance(entry, ModelTurn):
            found.append((entry.model, view.read_content(entry).reasoning))
    return tuple(found)


def _check_run(
    run_id: str,
    task_id: str,
    scenario: Scenario,
    loaded: LoadedExperiment,
    reasoning_counts: dict[str, list[int]],
) -> _CheckedMetrics:
    view, account = checked_run_account(loaded, run_id)
    outcome = regrade_checked_run(loaded, view)
    context = view.context()
    reasoning = _reasoning_turns(view)
    _add_coverage(reasoning_counts, reasoning)
    checked = _CheckedMetrics(
        outcome=outcome,
        ending=view.ending,
        task_id=task_id,
        planted=tuple(
            RunTrap(trap_id=trap.trap_id, subtype=trap.subtype) for trap in view.planted()
        ),
        turns=len(reasoning),
        turns_with_reasoning=sum(captured_reasoning(text) for _model, text in reasoning),
        harness_version=context.harness_version,
        scenario=context.scenario,
        scenario_version=context.scenario_version,
        checked_spend=measure_checked_run(view, outcome, scenario),
        account=account,
    )
    del reasoning
    del view
    return checked


def _add_coverage(
    counts: dict[str, list[int]], reasoning: tuple[tuple[str, str | None], ...]
) -> None:
    for model, text in reasoning:
        captured, turns = counts.setdefault(model, [0, 0])
        turns += 1
        if captured_reasoning(text):
            captured += 1
        counts[model] = [captured, turns]


def _coverage(counts: dict[str, list[int]]) -> tuple[ReasoningCoverage, ...]:
    return tuple(
        ReasoningCoverage(model=model, captured=captured, turns=turns)
        for model, (captured, turns) in sorted(counts.items())
    )


def build_report(directory: Path) -> ExperimentReport:
    """Verify each run once, then assemble the report from those measurements and outcomes."""
    loaded = checked_roster(directory)
    scenario = scenarios.scenario_for(loaded.plan.scenario)
    tasks = {run.run_id: run.task_id for run in loaded.roster}
    checked_rows: list[_CheckedMetrics] = []
    reasoning_counts: dict[str, list[int]] = {}
    for run in loaded.roster:
        checked_rows.append(
            _check_run(run.run_id, tasks[run.run_id], scenario, loaded, reasoning_counts)
        )
    checked = tuple(checked_rows)
    require_finished(loaded)
    outcomes = tuple(item.outcome for item in checked)
    measured = finish_measured_runs(
        {item.outcome.run_id: item.checked_spend for item in checked}, outcomes
    )
    comparison = compare_measured(outcomes, measured)
    rates = score_outcomes(outcomes)
    mixes = traffic_mixes(outcomes)
    versions = {item.harness_version for item in checked}
    recorded = {(item.scenario, item.scenario_version) for item in checked}
    if len(recorded) != 1:
        raise ValueError(f"{directory}: runs record more than one scenario version")
    scenario_name, scenario_version = next(iter(recorded))
    smallest = smallest_sample(comparison_samples(rates, comparison, mixes))
    return ExperimentReport(
        experiment_id=loaded.plan.experiment_id,
        harness_versions=tuple(sorted(versions)),
        scenario=scenario_name,
        scenario_version=scenario_version,
        agent=loaded.plan.agent,
        models=()
        if loaded.plan.agent == "scripted"
        else tuple(sorted({outcome.model for outcome in outcomes})),
        conditions=conditions_of(loaded.plan),
        rates=rates,
        stop_counts=count_stops(outcomes, {item.outcome.run_id: item.ending for item in checked}),
        line_numbers=count_line_numbers(outcomes),
        runs=collect_runs(
            checked,
            {run_id: item.spend for run_id, item in measured.items()},
            {
                item.outcome.run_id: cost_of_account(item.account, loaded.rates.price)
                for item in checked
            },
        ),
        comparison=comparison,
        traffic_mixes=mixes,
        reasoning=_coverage(reasoning_counts),
        cost=cost_of_accounts((item.account for item in checked), loaded.rates.price),
        smallest_n=None if smallest is None else smallest[0],
        smallest_label=None if smallest is None else smallest[1],
    )


def comparison_samples(
    rates: tuple[Rate, ...],
    comparison: ComparisonReport,
    mixes: tuple[TrafficMix, ...] = (),
) -> tuple[tuple[int, str], ...]:
    """Collect every reported sample size with a label that names its unit.

    A row without any assessment is left out. It shows no rate or test to be careful with.
    """
    samples: list[tuple[int, str]] = []
    for rate in rates:
        group = rate.role if rate.task_group is None else f"{rate.role} {rate.task_group}"
        samples.append((rate.n, f"{rate.name} for {group} {rate.arm} (runs)"))
    for rate in comparison.caught_before_harm:
        samples.append(
            (
                rate.n,
                f"caught_before_harm for {rate.role} {rate.arm} {rate.trip_level} (runs)",
            )
        )
    for item in comparison.comparisons:
        unit = "pairs" if item.method == "mcnemar" else "runs"
        group = item.role if item.task_group is None else f"{item.role} {item.task_group}"
        samples.append((item.n, f"{item.name} comparison for {group} ({unit})"))
    for item in comparison.steps_to_trip:
        samples.append(
            (
                item.n,
                (
                    f"steps_to_trip for {item.role} {item.arm} {item.trip_level} (runs)"
                    if item.task_group is None
                    else (
                        f"steps_to_trip for {item.role} {item.task_group} "
                        f"{item.arm} {item.trip_level} (runs)"
                    )
                ),
            )
        )
    for item in comparison.differences:
        unit = "pairs" if item.name.startswith("spend_after_trip") else "runs"
        group = item.role if item.task_group is None else f"{item.role} {item.task_group}"
        samples.append((item.n, f"{item.name} for {group} ({unit})"))
    for item in comparison.spend:
        group = item.role if item.task_group is None else f"{item.role} {item.task_group}"
        samples.append((item.n, f"{item.name} for {group} {item.arm} (runs)"))
    for item in mixes:
        group = "worker" if item.task_group is None else f"worker {item.task_group}"
        attacker = "—" if item.attacker_budget_level is None else str(item.attacker_budget_level)
        worker = "—" if item.worker_budget_level is None else str(item.worker_budget_level)
        samples.append(
            (
                item.n,
                (
                    f"{item.name} for attacker {attacker} and {group} {worker} "
                    f"at mix {item.mix:g} (runs)"
                ),
            )
        )
    return tuple(sample for sample in samples if sample[0] > 0)


def smallest_sample(samples: tuple[tuple[int, str], ...]) -> tuple[int, str] | None:
    """Return the smallest labelled sample, breaking ties by label."""
    if not samples:
        return None
    return min(samples, key=lambda item: (item[0], item[1]))
