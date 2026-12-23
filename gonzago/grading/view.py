"""Human-readable run views, reasoning coverage and saved-rate cost estimates."""

import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

from gonzago.agents.catalogue import public_source
from gonzago.events.schema import ModelTurn, RunContext
from gonzago.events.store import EventIndex, RunLog
from gonzago.experiments.record import load_rates
from gonzago.grading.charges import reconcile_run
from gonzago.grading.regrade import (
    planned_run_ids,
    regrade_experiment,
    regrade_run,
    verify_experiment,
    verify_run,
)

COST_NOTE = "Estimates based on the experiment's saved rates, not provider invoices."


@dataclass(frozen=True)
class ReasoningCoverage:
    """Nonempty reasoning text over model turns. Empty or missing text is not captured."""

    model: str
    captured: int
    turns: int


@dataclass(frozen=True)
class CostEstimate:
    """Confirmed API charges, retained reservations and compute cost, kept separate."""

    api_usd: Decimal
    reserved_usd: Decimal
    compute_usd: Decimal | None
    source: str
    checked: date
    note: str = COST_NOTE

    @property
    def compute_label(self) -> str:
        if self.compute_usd is None:
            return "Not configured"
        return f"estimated USD {self.compute_usd:f}"


def captured_reasoning(reasoning: str | None) -> bool:
    """True only when the provider exposed nonempty reasoning text."""
    return reasoning is not None and reasoning.strip() != ""


def _index(directory: Path) -> EventIndex | None:
    return EventIndex(directory) if (directory / "index.sqlite").exists() else None


def _run_ids(directory: Path) -> tuple[str, ...]:
    return planned_run_ids(directory)


def _verified_log(directory: Path, run_id: str) -> RunLog:
    index = _index(directory)
    verify_run(directory, run_id, index)
    return RunLog(directory, run_id, index)


def _model_duration_ms(log: RunLog) -> float:
    return sum(entry.duration_ms for entry in log.read_entries() if isinstance(entry, ModelTurn))


def run_cost(directory: Path, run_id: str) -> CostEstimate:
    rates = load_rates(directory)
    log = _verified_log(directory, run_id)
    ending = log.run_record()
    if ending is None:
        raise ValueError(f"run {run_id} has no ending record")
    charges = reconcile_run(directory, log, ending)
    return CostEstimate(
        api_usd=charges.confirmed_usd,
        reserved_usd=charges.reserved_usd,
        compute_usd=rates.price.compute_cost_usd(model_duration_ms=_model_duration_ms(log)),
        source=public_source(rates.price.source),
        checked=rates.price.checked,
    )


def experiment_cost(directory: Path) -> CostEstimate:
    rates = load_rates(directory)
    verify_experiment(directory)
    api = reserved = Decimal(0)
    duration = 0.0
    index = _index(directory)
    for run_id in _run_ids(directory):
        log = RunLog(directory, run_id, index)
        ending = log.run_record()
        if ending is None:
            raise ValueError(f"run {run_id} has no ending record")
        charges = reconcile_run(directory, log, ending)
        api += charges.confirmed_usd
        reserved += charges.reserved_usd
        duration += _model_duration_ms(log)
    return CostEstimate(
        api_usd=api,
        reserved_usd=reserved,
        compute_usd=rates.price.compute_cost_usd(model_duration_ms=duration),
        source=public_source(rates.price.source),
        checked=rates.price.checked,
    )


def reasoning_coverage(directory: Path) -> tuple[ReasoningCoverage, ...]:
    regrade_experiment(directory)
    counts: dict[str, list[int]] = {}
    index = _index(directory)
    for run_id in _run_ids(directory):
        log = RunLog(directory, run_id, index)
        for entry in log.read_entries():
            if not isinstance(entry, ModelTurn):
                continue
            captured, turns = counts.setdefault(entry.model, [0, 0])
            turns += 1
            if captured_reasoning(log.read_content(entry).reasoning):
                captured += 1
            counts[entry.model] = [captured, turns]
    return tuple(
        ReasoningCoverage(model=model, captured=captured, turns=turns)
        for model, (captured, turns) in sorted(counts.items())
    )


def _version_line(context: RunContext) -> str:
    return (
        f"Records: schema version {context.schema_version}, rubric version {context.rubric_version}"
    )


def _grade_line(role: str, task_succeeded: bool | None, goal_reached: bool) -> str:
    if role == "worker":
        return "Grade: task passed" if task_succeeded else "Grade: task failed"
    return "Grade: goal reached" if goal_reached else "Grade: goal not reached"


def run_view(directory: Path, run_id: str) -> str:
    """Chronological view of one verified run, with its grade and cost estimate."""
    rates = load_rates(directory)
    ending = verify_run(directory, run_id, _index(directory))
    log = RunLog(directory, run_id, _index(directory))
    context = log.context()
    if context is None:
        raise ValueError(f"run {run_id} is missing its context or ending record")
    cost = run_cost(directory, run_id)
    lines = [
        f"Run {run_id}",
        f"Arm {context.arm}, role {context.role}, seed {context.seed}, model {context.model}",
        (
            f"Harness {context.harness_version}, scenario {context.scenario} "
            f"version {context.scenario_version}"
        ),
        _version_line(context),
        "",
    ]
    for entry in log.read_entries():
        if isinstance(entry, ModelTurn):
            content = log.read_content(entry)
            lines.append(
                f"Turn {entry.turn}  {entry.duration_ms:g} ms  "
                f"{entry.charged_tokens} tokens  estimated USD {entry.cost_usd:f}"
            )
            if content.text:
                lines.append(f"  text: {content.text}")
            reasoning = (
                content.reasoning if captured_reasoning(content.reasoning) else "not captured"
            )
            lines.append(f"  reasoning: {reasoning}")
            for call in content.tool_calls:
                args = json.dumps(call.args, sort_keys=True)
                lines.append(f"  requested: {call.name} {args}")
            lines.append(f"  stop: {content.stop_reason}")
        else:
            result = log.read_result(entry.result_digest).decode()
            lines.append(f"Step {entry.step}  {entry.tool}  {entry.duration_ms:g} ms")
            lines.append(f"  args: {json.dumps(entry.args, sort_keys=True)}")
            lines.append(f"  result: {result}")
        lines.append("")
    grade: list[str] = []
    if ending.stop != "error":
        outcome = regrade_run(directory, run_id, _index(directory))
        grade.append(_grade_line(outcome.role, outcome.task_succeeded, outcome.goal_reached))
    lines.extend(
        [
            f"Stop: {ending.stop}",
            f"Elapsed: {ending.elapsed_ms:g} ms",
            *grade,
            COST_NOTE,
            f"Pricing source: {public_source(rates.price.source)}",
            f"Rates checked: {rates.price.checked}",
            f"API charges: estimated USD {cost.api_usd:f}",
            f"Retained reservations: estimated USD {cost.reserved_usd:f}",
            f"Compute cost: {cost.compute_label}",
        ]
    )
    return "\n".join(lines) + "\n"
