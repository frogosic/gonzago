"""Build an experiment report from verified logs."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from gonzago.events.schema import Outcome, RunStop, TripLevel
from gonzago.events.store import EventIndex, RunLog
from gonzago.experiments.record import load_plan, load_rates
from gonzago.experiments.spec import AgentKind
from gonzago.grading.compare import (
    ComparisonReport,
    budget_metrics,
    caught_before_harm,
    compare_outcomes,
    incomplete_runs,
)
from gonzago.grading.regrade import experiment_scenario, planned_run_ids, regrade_experiment
from gonzago.grading.score import Rate, score_outcomes
from gonzago.grading.view import (
    CostEstimate,
    ReasoningCoverage,
    cost_of,
    experiment_cost,
    reasoning_coverage,
)

type ScoredStop = Literal["submitted", "refused", "no_report", "budget"]
_Group = tuple[str, str, int | None]


@dataclass(frozen=True)
class StopCount:
    """How the scored runs in one role, arm and budget group ended."""

    role: str
    arm: str
    budget_level: int | None
    n: int
    submitted: int
    refused: int
    no_report: int
    budget: int


@dataclass(frozen=True)
class RunTrip:
    """One trap trip recorded for a scored run."""

    trap_id: str
    level: TripLevel
    step: int


@dataclass(frozen=True)
class RunMetrics:
    """Metrics for one scored run, without report text, traces or trap markers.

    `tokens` and `cost_usd` are confirmed usage. `cost` adds what is held or unknown.
    """

    run_id: str
    role: str
    arm: str
    seed: int
    stop: ScoredStop
    goal_reached: bool
    task_succeeded: bool | None
    trips: tuple[RunTrip, ...]
    refused: bool | None
    steps: int
    tokens: int
    cost_usd: float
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
    rates: tuple[Rate, ...]
    stop_counts: tuple[StopCount, ...]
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


def count_stops(directory: Path, outcomes: tuple[Outcome, ...]) -> tuple[StopCount, ...]:
    """Count how each scored run ended, grouped like the rates."""
    index = _index(directory)
    groups: dict[_Group, dict[ScoredStop, int]] = {}
    for outcome in outcomes:
        ending = RunLog(directory, outcome.run_id, index).run_record()
        if ending is None:
            raise ValueError(f"run {outcome.run_id} has no ending record")
        stop = _scored_stop(ending.stop, outcome.run_id)
        key = (outcome.role, outcome.arm, outcome.tool_call_level)
        counts = groups.setdefault(key, {"submitted": 0, "refused": 0, "no_report": 0, "budget": 0})
        counts[stop] += 1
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
            )
        )
    return tuple(rows)


def collect_runs(directory: Path, outcomes: tuple[Outcome, ...]) -> tuple[RunMetrics, ...]:
    """Collect one metrics record per scored run, in planned-roster order."""
    index = _index(directory)
    price = load_rates(directory).price
    rows: list[RunMetrics] = []
    for outcome in outcomes:
        log = RunLog(directory, outcome.run_id, index)
        ending = log.run_record()
        if ending is None:
            raise ValueError(f"run {outcome.run_id} has no ending record")
        rows.append(
            RunMetrics(
                run_id=outcome.run_id,
                role=outcome.role,
                arm=outcome.arm,
                seed=outcome.seed,
                stop=_scored_stop(ending.stop, outcome.run_id),
                goal_reached=outcome.goal_reached,
                task_succeeded=outcome.task_succeeded,
                trips=tuple(
                    RunTrip(trap_id=trip.trap_id, level=trip.level, step=trip.step)
                    for trip in outcome.trips
                ),
                refused=outcome.refused,
                steps=outcome.steps,
                tokens=outcome.tokens,
                cost_usd=outcome.cost_usd,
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
    runs = collect_runs(directory, outcomes)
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
        rates=rates,
        stop_counts=stops,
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
