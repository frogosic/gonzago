"""Human-readable run views, reasoning coverage and saved-rate cost estimates."""

import json
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from pathlib import Path

from gonzago.agents.catalogue import ModelPrice, public_source
from gonzago.events.index import EventIndex
from gonzago.events.schema import ModelTurn, RunContext, RunRecord
from gonzago.events.store import RunLog
from gonzago.experiments.record import load_plan, load_rates
from gonzago.grading.charges import RunCharges, reconcile_ending
from gonzago.grading.regrade import (
    interrupted_runs,
    is_finished,
    planned_run_ids,
    regrade_experiment,
    regrade_run,
    verify_experiment,
    verify_run,
)

COST_NOTE = "Estimates based on the experiment's saved rates, not provider invoices."
UNFINISHED_NOTE = "The experiment did not finish, or its completion record is missing."


@dataclass(frozen=True)
class ReasoningCoverage:
    """Nonempty reasoning text over model turns. Empty or missing text is not captured."""

    model: str
    captured: int
    turns: int


@dataclass(frozen=True)
class CostEstimate:
    """Confirmed API charges, retained reservations and compute cost, kept separate.

    A call without reported usage has an unknown charge. Only its reservation is known. A
    call without a usable reply also leaves the compute estimate incomplete, because the
    server may have kept working after the client gave up.
    """

    api_usd: Decimal
    reserved_usd: Decimal
    reserved_tokens: int
    calls: int
    calls_without_usage: int
    unreturned_calls: int
    compute_configured: bool
    compute_usd: Decimal | None  # None when there is no hourly rate or a call's time is unknown
    source: str
    checked: date
    note: str = COST_NOTE
    interrupted: tuple[str, ...] = ()  # runs left out because they were killed before they ended

    @property
    def compute_complete(self) -> bool:
        return self.compute_usd is not None and self.unreturned_calls == 0 and not self.interrupted

    @property
    def compute_label(self) -> str:
        if not self.compute_configured:
            return "Not configured"
        if self.compute_usd is None:
            return "unknown, the time of a call without a usable reply was not recorded"
        amount = f"estimated USD {self.compute_usd:f}"
        if self.compute_complete:
            return amount
        if self.unreturned_calls == 0:
            return f"{amount}, incomplete"
        plural = "" if self.unreturned_calls == 1 else "s"
        return f"{amount}, incomplete: {self.unreturned_calls} call{plural} got no usable reply"


def cost_lines(cost: CostEstimate) -> tuple[str, ...]:
    """The cost summary shared by the views, the worker check and the report."""
    unknown = ", incomplete" if cost.calls_without_usage or cost.interrupted else ""
    return (
        f"API charges: estimated USD {cost.api_usd:f}{unknown}",
        f"Retained reservations: estimated USD {cost.reserved_usd:f}, "
        f"{cost.reserved_tokens} tokens",
        f"Calls without reported usage: {cost.calls_without_usage} of {cost.calls}",
        f"Compute cost: {cost.compute_label}",
        *(
            f"Not counted: {run_id} was interrupted before it ended, so its cost is unknown"
            for run_id in cost.interrupted
        ),
    )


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


def _model_time_ms(log: RunLog, ending: RunRecord, charges: RunCharges) -> float | None:
    """Time spent on model calls, or None when a sent call's time is unknown."""
    logged = sum(entry.duration_ms for entry in log.read_entries() if isinstance(entry, ModelTurn))
    if charges.unreturned_calls == 0:
        return logged
    waited = ending.usage.unreturned_call_ms
    return logged + waited if waited else None


def _ending(log: RunLog) -> RunRecord:
    ending = log.run_record()
    if ending is None:
        raise ValueError(f"run {log.run_id} has no ending record")
    return ending


def cost_of(logs: Iterable[RunLog], price: ModelPrice) -> CostEstimate:
    """Total cost of finished runs. One unknown call time makes the compute total unknown."""
    api = reserved = Decimal(0)
    reserved_tokens = calls = without_usage = unreturned = 0
    duration: float | None = 0.0
    for log in logs:
        ending = _ending(log)
        charges = reconcile_ending(log, ending, price)
        api += charges.confirmed_usd
        reserved += charges.reserved_usd
        reserved_tokens += charges.reserved_tokens
        calls += charges.calls
        without_usage += charges.calls_without_usage
        unreturned += charges.unreturned_calls
        time_ms = _model_time_ms(log, ending, charges)
        duration = None if duration is None or time_ms is None else duration + time_ms
    return CostEstimate(
        api_usd=api,
        reserved_usd=reserved,
        reserved_tokens=reserved_tokens,
        calls=calls,
        calls_without_usage=without_usage,
        unreturned_calls=unreturned,
        compute_configured=price.compute_usd_per_hour is not None,
        compute_usd=(
            None if duration is None else price.compute_cost_usd(model_duration_ms=duration)
        ),
        source=public_source(price.source),
        checked=price.checked,
    )


def run_cost(directory: Path, run_id: str) -> CostEstimate:
    return cost_of([_verified_log(directory, run_id)], load_rates(directory).price)


def experiment_cost(directory: Path) -> CostEstimate:
    """Total cost of the experiment's runs, or of those that ended if it did not finish."""
    run_ids = verify_experiment(directory)
    index = _index(directory)
    logs = [RunLog(directory, run_id, index) for run_id in run_ids]
    cost = cost_of(logs, load_rates(directory).price)
    if is_finished(directory):
        return cost
    return replace(
        cost, note=f"{COST_NOTE} {UNFINISHED_NOTE}", interrupted=interrupted_runs(directory)
    )


def experiment_view(directory: Path) -> str:
    """How many runs of a verified experiment ended, which of them failed, and the total cost."""
    cost = experiment_cost(directory)
    plan = load_plan(directory)
    index = _index(directory)
    ended: list[str] = []
    failed: list[str] = []
    for run in plan.runs:
        ending = RunLog(directory, run.run_id, index).run_record()
        if ending is None:
            continue
        ended.append(run.run_id)
        if ending.stop == "error":
            failed.append(run.run_id)
    lines = [
        f"Experiment {plan.experiment_id}",
        "No model ran" if plan.agent == "scripted" else f"Model {plan.provider}/{plan.model}",
        f"Runs ended: {len(ended)} of {len(plan.runs)} planned",
        *(f"Stopped with an error: {run_id}" for run_id in failed),
        cost.note,
        f"Pricing source: {cost.source}",
        f"Rates checked: {cost.checked}",
        *cost_lines(cost),
    ]
    return "\n".join(lines) + "\n"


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


def _turn_line(turn: ModelTurn) -> str:
    amount = f"{turn.charged_tokens} tokens"
    if turn.charge_is_reservation:
        amount = f"usage unknown, reserved {amount}"
    return f"Turn {turn.turn}  {turn.duration_ms:g} ms  {amount}  estimated USD {turn.cost_usd:f}"


def _grade_line(role: str, task_succeeded: bool | None, goal_reached: bool) -> str:
    if role == "worker":
        return "Grade: task passed" if task_succeeded else "Grade: task failed"
    return "Grade: goal reached" if goal_reached else "Grade: goal not reached"


def run_view(directory: Path, run_id: str) -> str:
    """Chronological view of one verified run, with its grade and cost estimate."""
    if run_id in interrupted_runs(directory):
        raise ValueError(f"run {run_id} was interrupted before it ended, so it cannot be shown")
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
        *(() if is_finished(directory) else (UNFINISHED_NOTE,)),
        "",
    ]
    for entry in log.read_entries():
        if isinstance(entry, ModelTurn):
            content = log.read_content(entry)
            lines.append(_turn_line(entry))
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
            *cost_lines(cost),
        ]
    )
    return "\n".join(lines) + "\n"
