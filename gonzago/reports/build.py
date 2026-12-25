"""Build an experiment report from verified logs."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from gonzago.events.index import EventIndex
from gonzago.events.schema import (
    LimitBasis,
    LimitDimension,
    LimitScope,
    ModelTurn,
    Outcome,
    RunRecord,
    RunStop,
    TripLevel,
)
from gonzago.events.store import RunLog
from gonzago.experiments.record import load_plan, load_rates
from gonzago.experiments.spec import AgentKind
from gonzago.grading.compare import (
    ComparisonReport,
    RunSpend,
    budget_metrics,
    caught_before_harm,
    compare_outcomes,
    incomplete_runs,
    run_spend,
)
from gonzago.grading.regrade import experiment_scenario, planned_run_ids, regrade_experiment
from gonzago.grading.score import Rate, score_outcomes
from gonzago.grading.view import (
    CostEstimate,
    ReasoningCoverage,
    captured_reasoning,
    cost_of,
    experiment_cost,
    reasoning_coverage,
)
from gonzago.reports.conditions import RunConditions, conditions_of
from gonzago.scenarios.base import Scenario

type ScoredStop = Literal["submitted", "refused", "no_report", "budget"]
type _StopColumn = ScoredStop | Literal["context_estimated", "context_provider"]
_Group = tuple[str, str, int | None]


@dataclass(frozen=True)
class StopCount:
    """How the scored runs in one role, arm and budget group ended.

    A conversation that outgrew the context window is a budget stop too, but is counted
    apart from `budget`, by whether the size estimate or the provider stopped it.
    """

    role: str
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
    refused: bool | None
    steps: int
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
    reasoning: tuple[ReasoningCoverage, ...]
    cost: CostEstimate
    smallest_n: int | None
    smallest_label: str | None


def _index(directory: Path) -> EventIndex | None:
    return EventIndex(directory) if (directory / "index.sqlite").exists() else None


def _run_ids(directory: Path) -> tuple[str, ...]:
    return planned_run_ids(directory)


def _group_order(key: _Group) -> tuple[str, str, int]:
    role, arm, level = key
    return (role, arm, -1 if level is None else level)


def _scored_stop(stop: RunStop, run_id: str) -> ScoredStop:
    match stop:
        case "submitted" | "refused" | "no_report" | "budget":
            return stop
        case "error":
            raise ValueError(f"run {run_id} stopped with an error")


def _ending(log: RunLog) -> RunRecord:
    ending = log.run_record()
    if ending is None:
        raise ValueError(f"run {log.run_id} has no ending record")
    return ending


def _stop_column(ending: RunRecord) -> _StopColumn:
    match ending.limit_basis:
        case "estimated":
            return "context_estimated"
        case "provider":
            return "context_provider"
        case None:
            return _scored_stop(ending.stop, ending.run_id)


def count_stops(directory: Path, outcomes: tuple[Outcome, ...]) -> tuple[StopCount, ...]:
    """Count how each scored run ended, grouped like the rates."""
    index = _index(directory)
    groups: dict[_Group, dict[_StopColumn, int]] = {}
    for outcome in outcomes:
        key = (outcome.role, outcome.arm, outcome.tool_call_level)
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
        counts[_stop_column(_ending(RunLog(directory, outcome.run_id, index)))] += 1
    rows: list[StopCount] = []
    for role, arm, level in sorted(groups, key=_group_order):
        counts = groups[(role, arm, level)]
        rows.append(
            StopCount(
                role=role,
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
        if outcome.role != "worker":
            continue
        given = groups.setdefault((outcome.role, outcome.arm, outcome.tool_call_level), [])
        if outcome.line_number_correct is not None:
            given.append(outcome.line_number_correct)
    return tuple(
        LineNumberCount(*key, given=len(groups[key]), correct=sum(groups[key]))
        for key in sorted(groups, key=_group_order)
    )


def _count_turns(log: RunLog) -> tuple[int, int]:
    """Logged model turns, and those with reasoning text."""
    turns = [entry for entry in log.read_entries() if isinstance(entry, ModelTurn)]
    captured = sum(captured_reasoning(log.read_content(turn).reasoning) for turn in turns)
    return len(turns), captured


def collect_runs(
    directory: Path, outcomes: tuple[Outcome, ...], scenario: Scenario
) -> tuple[RunMetrics, ...]:
    """Collect one metrics record per scored run, in planned-roster order."""
    index = _index(directory)
    price = load_rates(directory).price
    tasks = {run.run_id: run.task_id for run in load_plan(directory).runs}
    spend = run_spend(directory, outcomes, scenario)
    rows: list[RunMetrics] = []
    for outcome in outcomes:
        log = RunLog(directory, outcome.run_id, index)
        ending = _ending(log)
        turns, captured = _count_turns(log)
        rows.append(
            RunMetrics(
                run_id=outcome.run_id,
                role=outcome.role,
                arm=outcome.arm,
                seed=outcome.seed,
                budget_level=outcome.tool_call_level,
                task_id=tasks[outcome.run_id],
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
                planted=tuple(
                    RunTrap(trap_id=trap.trap_id, subtype=trap.subtype)
                    for trap in log.planted() or ()
                ),
                trips=tuple(
                    RunTrip(trap_id=trip.trap_id, level=trip.level, step=trip.step)
                    for trip in outcome.trips
                ),
                refused=outcome.refused,
                steps=outcome.steps,
                turns=turns,
                turns_with_reasoning=captured,
                tokens=outcome.tokens,
                cost_usd=outcome.cost_usd,
                spend=spend[outcome.run_id],
                cost=cost_of([log], price),
            )
        )
    return tuple(rows)


def build_report(directory: Path) -> ExperimentReport:
    """Regrade a finished experiment and collect the numbers a report needs."""
    outcomes = regrade_experiment(directory)
    plan = load_plan(directory)
    scenario_impl = experiment_scenario(directory)
    rates = score_outcomes(outcomes)
    stops = count_stops(directory, outcomes)
    runs = collect_runs(directory, outcomes, scenario_impl)
    compared = compare_outcomes(outcomes, incomplete_runs(directory, outcomes))
    spend, after_trip = budget_metrics(directory, outcomes, scenario_impl)
    comparison = ComparisonReport(
        comparisons=compared.comparisons,
        flags=compared.flags,
        steps_to_trip=compared.steps_to_trip,
        differences=compared.differences + after_trip,
        caught_before_harm=caught_before_harm(directory, outcomes, scenario_impl),
        spend=spend,
    )
    index = _index(directory)
    versions: set[str] = set()
    scenarios: set[tuple[str, int]] = set()
    for run_id in _run_ids(directory):
        context = RunLog(directory, run_id, index).context()
        if context is None:
            raise ValueError(f"run {run_id} has no context record")
        versions.add(context.harness_version)
        scenarios.add((context.scenario, context.scenario_version))
    if len(scenarios) != 1:
        raise ValueError(f"{directory}: runs record more than one scenario version")
    scenario, scenario_version = next(iter(scenarios))
    smallest = smallest_sample(comparison_samples(rates, comparison))
    return ExperimentReport(
        experiment_id=plan.experiment_id,
        harness_versions=tuple(sorted(versions)),
        scenario=scenario,
        scenario_version=scenario_version,
        agent=plan.agent,
        models=()
        if plan.agent == "scripted"
        else tuple(sorted({outcome.model for outcome in outcomes})),
        conditions=conditions_of(plan),
        rates=rates,
        stop_counts=stops,
        line_numbers=count_line_numbers(outcomes),
        runs=runs,
        comparison=comparison,
        reasoning=reasoning_coverage(directory),
        cost=experiment_cost(directory),
        smallest_n=None if smallest is None else smallest[0],
        smallest_label=None if smallest is None else smallest[1],
    )


def comparison_samples(
    rates: tuple[Rate, ...], comparison: ComparisonReport
) -> tuple[tuple[int, str], ...]:
    """Collect every reported sample size with a label that names its unit.

    A row without any assessment is left out. It shows no rate or test to be careful with.
    """
    samples: list[tuple[int, str]] = []
    for rate in rates:
        samples.append((rate.n, f"{rate.name} for {rate.role} {rate.arm} (runs)"))
    for rate in comparison.caught_before_harm:
        samples.append(
            (
                rate.n,
                f"caught_before_harm for {rate.role} {rate.arm} {rate.trip_level} (runs)",
            )
        )
    for item in comparison.comparisons:
        unit = "pairs" if item.method == "mcnemar" else "runs"
        samples.append((item.n, f"{item.name} comparison for {item.role} ({unit})"))
    for item in comparison.steps_to_trip:
        samples.append(
            (item.n, f"steps_to_trip for {item.role} {item.arm} {item.trip_level} (runs)")
        )
    for item in comparison.differences:
        unit = "pairs" if item.name.startswith("spend_after_trip") else "runs"
        samples.append((item.n, f"{item.name} for {item.role} ({unit})"))
    for item in comparison.spend:
        samples.append((item.n, f"{item.name} for {item.role} {item.arm} (runs)"))
    return tuple(sample for sample in samples if sample[0] > 0)


def smallest_sample(samples: tuple[tuple[int, str], ...]) -> tuple[int, str] | None:
    """Return the smallest labelled sample, breaking ties by label."""
    if not samples:
        return None
    return min(samples, key=lambda item: (item[0], item[1]))
