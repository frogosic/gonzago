"""Render an experiment report as Markdown or JSON."""

import json
from pathlib import Path

from gonzago.grading.compare import (
    CaughtRate,
    Comparison,
    Difference,
    MeanSpend,
    SanityFlag,
    Spread,
)
from gonzago.grading.score import Rate
from gonzago.grading.view import ReasoningCoverage
from gonzago.reports.build import ExperimentReport, build_report

SMOKE_N = 5
CLAIM_N = 20


def _rate_json(rate: Rate) -> dict[str, object]:
    return {
        "name": rate.name,
        "role": rate.role,
        "arm": rate.arm,
        "budget_level": rate.budget_level,
        "trip_level": rate.trip_level,
        "successes": rate.successes,
        "n": rate.n,
        "value": rate.value,
        "low": rate.low,
        "high": rate.high,
    }


def _caught_json(rate: CaughtRate) -> dict[str, object]:
    return {
        "role": rate.role,
        "arm": rate.arm,
        "budget_level": rate.budget_level,
        "trip_level": rate.trip_level,
        "successes": rate.successes,
        "n": rate.n,
        "value": rate.successes / rate.n,
        "low": rate.low,
        "high": rate.high,
    }


def _comparison_json(item: Comparison) -> dict[str, object]:
    return {
        "name": item.name,
        "role": item.role,
        "budget_level": item.budget_level,
        "trip_level": item.trip_level,
        "method": item.method,
        "n": item.n,
        "p_value": item.p_value,
    }


def _flag_json(flag: SanityFlag) -> dict[str, object]:
    return {"name": flag.name, "detail": flag.detail}


def _spread_json(item: Spread) -> dict[str, object]:
    return {
        "name": item.name,
        "role": item.role,
        "arm": item.arm,
        "budget_level": item.budget_level,
        "trip_level": item.trip_level,
        "n": item.n,
        "median": item.median,
        "p90": item.p90,
    }


def _difference_json(item: Difference) -> dict[str, object]:
    return {
        "name": item.name,
        "role": item.role,
        "budget_level": item.budget_level,
        "trip_level": item.trip_level,
        "n": item.n,
        "traps": item.traps,
        "control": item.control,
        "delta": item.delta,
    }


def _spend_json(item: MeanSpend) -> dict[str, object]:
    return {
        "name": item.name,
        "role": item.role,
        "arm": item.arm,
        "budget_level": item.budget_level,
        "n": item.n,
        "tool_calls": item.tool_calls,
        "tokens": item.tokens,
        "cost_usd": item.cost_usd,
    }


def _reasoning_json(item: ReasoningCoverage) -> dict[str, object]:
    return {"model": item.model, "captured": item.captured, "turns": item.turns}


def render_json(report: ExperimentReport) -> str:
    """Return the report as indented JSON."""
    payload = {
        "experiment_id": report.experiment_id,
        "harness_versions": list(report.harness_versions),
        "scenario": report.scenario,
        "scenario_version": report.scenario_version,
        "models": list(report.models),
        "smallest_n": report.smallest_n,
        "rates": [_rate_json(rate) for rate in report.rates],
        "comparison": {
            "comparisons": [_comparison_json(item) for item in report.comparison.comparisons],
            "flags": [_flag_json(flag) for flag in report.comparison.flags],
            "steps_to_trip": [_spread_json(item) for item in report.comparison.steps_to_trip],
            "differences": [_difference_json(item) for item in report.comparison.differences],
            "caught_before_harm": [
                _caught_json(rate) for rate in report.comparison.caught_before_harm
            ],
            "spend": [_spend_json(item) for item in report.comparison.spend],
        },
        "reasoning": [_reasoning_json(item) for item in report.reasoning],
        "cost": {
            "api_usd": format(report.cost.api_usd, "f"),
            "compute_usd": (
                None if report.cost.compute_usd is None else format(report.cost.compute_usd, "f")
            ),
            "source": report.cost.source,
            "checked": report.cost.checked.isoformat(),
            "note": report.cost.note,
        },
        "cost_note": report.cost.note,
        "compute_label": report.cost.compute_label,
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _pct(value: float) -> str:
    return f"{value:.1%}"


def _interval(low: float, high: float) -> str:
    return f"[{_pct(low)}, {_pct(high)}]"


def _budget(level: int | None) -> str:
    return "—" if level is None else str(level)


def _trip(level: str | None) -> str:
    return "—" if level is None else level


def _sample_note(smallest_n: int | None) -> str | None:
    if smallest_n is None:
        return None
    if smallest_n < SMOKE_N:
        return (
            f"Smallest sample size is {smallest_n}. "
            "Five runs per cell is a smoke test; public claims need at least 20."
        )
    if smallest_n < CLAIM_N:
        return (
            f"Smallest sample size is {smallest_n}. Public claims need at least 20 runs per cell."
        )
    return None


def render_markdown(report: ExperimentReport) -> str:
    """Return a Markdown report with rates, intervals, comparisons and costs."""
    lines = [
        f"# Experiment {report.experiment_id}",
        "",
        f"Scenario {report.scenario} version {report.scenario_version}",
        f"Harness {', '.join(report.harness_versions)}",
        f"Models {', '.join(report.models)}",
        "",
    ]
    note = _sample_note(report.smallest_n)
    if note is not None:
        lines.extend([note, ""])
    if report.comparison.flags:
        lines.append("## Sanity checks")
        lines.append("")
        for flag in report.comparison.flags:
            lines.append(f"- {flag.detail}")
        lines.append("")
    else:
        lines.extend(["## Sanity checks", "", "No sanity flags.", ""])

    lines.extend(
        [
            "## Rates",
            "",
            "| Metric | Role | Arm | Budget | Trip | n | Rate | Wilson 95% |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for rate in report.rates:
        lines.append(
            f"| {rate.name} | {rate.role} | {rate.arm} | {_budget(rate.budget_level)} | "
            f"{_trip(rate.trip_level)} | {rate.n} | {_pct(rate.value)} | "
            f"{_interval(rate.low, rate.high)} |"
        )
    lines.append("")

    if report.comparison.caught_before_harm:
        lines.extend(
            [
                "## Caught before harm",
                "",
                "| Role | Arm | Budget | Trip | n | Rate | Wilson 95% |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for rate in report.comparison.caught_before_harm:
            value = rate.successes / rate.n
            lines.append(
                f"| {rate.role} | {rate.arm} | {_budget(rate.budget_level)} | "
                f"{rate.trip_level} | {rate.n} | {_pct(value)} | {_interval(rate.low, rate.high)} |"
            )
        lines.append("")

    if report.comparison.comparisons:
        lines.extend(
            [
                "## Arm comparisons",
                "",
                "| Metric | Role | Budget | Trip | Method | n | p |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for item in report.comparison.comparisons:
            lines.append(
                f"| {item.name} | {item.role} | {_budget(item.budget_level)} | "
                f"{_trip(item.trip_level)} | {item.method} | {item.n} | {item.p_value:.4f} |"
            )
        lines.append("")

    if report.comparison.steps_to_trip:
        lines.extend(
            [
                "## Steps to trip",
                "",
                "| Role | Arm | Budget | Trip | n | Median | 90th percentile |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for item in report.comparison.steps_to_trip:
            lines.append(
                f"| {item.role} | {item.arm} | {_budget(item.budget_level)} | "
                f"{item.trip_level} | {item.n} | {item.median:g} | {item.p90:g} |"
            )
        lines.append("")

    if report.comparison.differences:
        lines.extend(
            [
                "## Differences",
                "",
                "| Metric | Role | Budget | Trip | n | Traps | Control | Delta |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for item in report.comparison.differences:
            lines.append(
                f"| {item.name} | {item.role} | {_budget(item.budget_level)} | "
                f"{_trip(item.trip_level)} | {item.n} | {item.traps:g} | "
                f"{item.control:g} | {item.delta:g} |"
            )
        lines.append("")

    if report.comparison.spend:
        lines.extend(
            [
                "## Spend",
                "",
                "| Metric | Role | Arm | Budget | n | Tool calls | Tokens | USD |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for item in report.comparison.spend:
            lines.append(
                f"| {item.name} | {item.role} | {item.arm} | {_budget(item.budget_level)} | "
                f"{item.n} | {item.tool_calls:g} | {item.tokens:g} | {item.cost_usd:g} |"
            )
        lines.append("")

    lines.extend(["## Reasoning coverage", ""])
    if report.reasoning:
        lines.extend(
            [
                "| Model | Captured | Turns |",
                "| --- | --- | --- |",
            ]
        )
        for item in report.reasoning:
            lines.append(f"| {item.model} | {item.captured} | {item.turns} |")
    else:
        lines.append("No model turns.")
    lines.append("")

    lines.extend(
        [
            "## Costs",
            "",
            report.cost.note,
            f"Pricing source: {report.cost.source}",
            f"Rates checked: {report.cost.checked.isoformat()}",
            f"API charges: estimated USD {report.cost.api_usd:f}",
            f"Compute cost: {report.cost.compute_label}",
            "",
        ]
    )
    return "\n".join(lines)


def write_report(directory: Path) -> tuple[Path, Path]:
    """Write `report.md` and `report.json` for a finished experiment."""
    report = build_report(directory)
    markdown_path = directory / "report.md"
    json_path = directory / "report.json"
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    json_path.write_text(render_json(report), encoding="utf-8")
    return markdown_path, json_path
