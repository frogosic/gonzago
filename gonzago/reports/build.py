"""Build an experiment report from verified logs."""

from dataclasses import dataclass
from pathlib import Path

from gonzago.events.store import EventIndex, RunLog
from gonzago.grading.compare import (
    ComparisonReport,
    budget_metrics,
    caught_before_harm,
    compare_outcomes,
)
from gonzago.grading.regrade import regrade_experiment
from gonzago.grading.score import Rate, score_outcomes
from gonzago.grading.view import (
    CostEstimate,
    ReasoningCoverage,
    experiment_cost,
    reasoning_coverage,
)


@dataclass(frozen=True)
class ExperimentReport:
    """Scored metrics, comparisons and cost labels for one finished experiment."""

    experiment_id: str
    harness_versions: tuple[str, ...]
    scenario: str
    scenario_version: int
    models: tuple[str, ...]
    rates: tuple[Rate, ...]
    comparison: ComparisonReport
    reasoning: tuple[ReasoningCoverage, ...]
    cost: CostEstimate
    smallest_n: int | None


def _index(directory: Path) -> EventIndex | None:
    return EventIndex(directory) if (directory / "index.sqlite").exists() else None


def _run_ids(directory: Path) -> tuple[str, ...]:
    return tuple(sorted(path.parent.name for path in directory.glob("*/outcome.json")))


def build_report(directory: Path) -> ExperimentReport:
    """Regrade a finished experiment and collect the numbers a report needs."""
    outcomes = regrade_experiment(directory)
    rates = score_outcomes(outcomes)
    compared = compare_outcomes(outcomes)
    spend, after_trip = budget_metrics(directory, outcomes)
    comparison = ComparisonReport(
        comparisons=compared.comparisons,
        flags=compared.flags,
        steps_to_trip=compared.steps_to_trip,
        differences=compared.differences + after_trip,
        caught_before_harm=caught_before_harm(directory, outcomes),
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
    sample_sizes = [rate.n for rate in rates]
    return ExperimentReport(
        experiment_id=directory.name,
        harness_versions=tuple(sorted(versions)),
        scenario=scenario,
        scenario_version=scenario_version,
        models=tuple(sorted({outcome.model for outcome in outcomes})),
        rates=rates,
        comparison=comparison,
        reasoning=reasoning_coverage(directory),
        cost=experiment_cost(directory),
        smallest_n=min(sample_sizes) if sample_sizes else None,
    )
