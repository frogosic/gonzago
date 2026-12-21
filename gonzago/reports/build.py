"""Build an experiment report from verified logs."""

from dataclasses import dataclass
from pathlib import Path

from gonzago.events.store import EventIndex, RunLog
from gonzago.experiments.record import load_plan
from gonzago.experiments.spec import AgentKind
from gonzago.grading.compare import (
    ComparisonReport,
    budget_metrics,
    caught_before_harm,
    compare_outcomes,
)
from gonzago.grading.regrade import experiment_scenario, planned_run_ids, regrade_experiment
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
    agent: AgentKind
    models: tuple[str, ...]
    rates: tuple[Rate, ...]
    comparison: ComparisonReport
    reasoning: tuple[ReasoningCoverage, ...]
    cost: CostEstimate
    smallest_n: int | None
    smallest_label: str | None


def _index(directory: Path) -> EventIndex | None:
    return EventIndex(directory) if (directory / "index.sqlite").exists() else None


def _run_ids(directory: Path) -> tuple[str, ...]:
    return planned_run_ids(directory)


def build_report(directory: Path) -> ExperimentReport:
    """Regrade a finished experiment and collect the numbers a report needs."""
    outcomes = regrade_experiment(directory)
    plan = load_plan(directory)
    scenario_impl = experiment_scenario(directory)
    rates = score_outcomes(outcomes)
    compared = compare_outcomes(outcomes)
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
        comparison=comparison,
        reasoning=reasoning_coverage(directory),
        cost=experiment_cost(directory),
        smallest_n=None if smallest is None else smallest[0],
        smallest_label=None if smallest is None else smallest[1],
    )


def comparison_samples(
    rates: tuple[Rate, ...], comparison: ComparisonReport
) -> tuple[tuple[int, str], ...]:
    """Collect every reported sample size with a label that names its unit."""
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
    return tuple(samples)


def smallest_sample(samples: tuple[tuple[int, str], ...]) -> tuple[int, str] | None:
    """Return the smallest labelled sample, breaking ties by label."""
    if not samples:
        return None
    return min(samples, key=lambda item: (item[0], item[1]))
