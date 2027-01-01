"""Human-readable run views, reasoning coverage and saved-rate cost estimates."""

import json
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from pathlib import Path

from gonzago.agents.catalogue import ModelPrice, public_source
from gonzago.events.evidence import VerifiedRun
from gonzago.events.schema import Exposure, ModelTurn, RunContext, RunRecord, Timing, Trip
from gonzago.events.store import RunLog
from gonzago.events.timefmt import format_utc
from gonzago.experiments.load import LoadedExperiment, load_experiment
from gonzago.grading.charges import RunAccount, reconcile_ending
from gonzago.grading.regrade import (
    CheckedExperiment,
    checked_roster,
    interrupted_runs,
    load_checked_experiment,
    regrade_checked_run,
    require_finished,
    verified_checked_account,
)
from gonzago.grading.statements import FirstSuspicion, first_explicit_suspicion
from gonzago.grading.study import worker_role
from gonzago.traps.milestones import Milestone, observed_milestones
from gonzago.traps.timing import timing_class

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


def _ending(log: RunLog | VerifiedRun) -> RunRecord:
    if isinstance(log, VerifiedRun):
        return log.ending
    ending = log.run_record()
    if ending is None:
        raise ValueError(f"run {log.run_id} has no ending record")
    return ending


@dataclass
class _CostTotals:
    api: Decimal = Decimal(0)
    reserved: Decimal = Decimal(0)
    reserved_tokens: int = 0
    calls: int = 0
    without_usage: int = 0
    unreturned: int = 0
    duration: float | None = 0.0

    def add(self, account: RunAccount) -> None:
        charges = account.charges
        self.api += charges.confirmed_usd
        self.reserved += charges.reserved_usd
        self.reserved_tokens += charges.reserved_tokens
        self.calls += charges.calls
        self.without_usage += charges.calls_without_usage
        self.unreturned += charges.unreturned_calls
        time_ms = account.model_duration_ms
        self.duration = (
            None if self.duration is None or time_ms is None else self.duration + time_ms
        )

    def estimate(self, price: ModelPrice) -> CostEstimate:
        return CostEstimate(
            api_usd=self.api,
            reserved_usd=self.reserved,
            reserved_tokens=self.reserved_tokens,
            calls=self.calls,
            calls_without_usage=self.without_usage,
            unreturned_calls=self.unreturned,
            compute_configured=price.compute_usd_per_hour is not None,
            compute_usd=(
                None
                if self.duration is None
                else price.compute_cost_usd(model_duration_ms=self.duration)
            ),
            source=public_source(price.source),
            checked=price.checked,
        )


def cost_of(logs: Iterable[RunLog | VerifiedRun], price: ModelPrice) -> CostEstimate:
    """Total cost of finished runs. One unknown call time makes the compute total unknown."""
    totals = _CostTotals()
    for log in logs:
        totals.add(reconcile_ending(log, _ending(log), price))
    return totals.estimate(price)


def cost_of_account(account: RunAccount, price: ModelPrice) -> CostEstimate:
    """Cost of one verified run from the account already reconciled for this operation."""
    return _run_cost(account, price)


def cost_of_accounts(accounts: Iterable[RunAccount], price: ModelPrice) -> CostEstimate:
    """Total cost of verified runs from the accounts already reconciled for this operation."""
    totals = _CostTotals()
    for account in accounts:
        totals.add(account)
    return totals.estimate(price)


def _cost_of_checked(
    loaded: LoadedExperiment, run_ids: tuple[str, ...]
) -> tuple[CostEstimate, tuple[str, ...]]:
    """Cost each verified run from the evidence and rates already loaded for this operation."""
    price = loaded.rates.price
    totals = _CostTotals()
    failed: list[str] = []
    for run_id in run_ids:
        view, account = verified_checked_account(loaded.directory, run_id, loaded)
        totals.add(account)
        if view.ending.stop == "error":
            failed.append(run_id)
        del view
    return totals.estimate(price), tuple(failed)


def _unfinished_cost(cost: CostEstimate, interrupted: tuple[str, ...]) -> CostEstimate:
    return replace(
        cost,
        note=f"{COST_NOTE} {UNFINISHED_NOTE}",
        interrupted=interrupted,
    )


def _checked_cost(directory: Path) -> tuple[CheckedExperiment, CostEstimate, tuple[str, ...]]:
    """Classify, verify and cost an experiment from one loaded snapshot."""
    checked = load_checked_experiment(directory)
    cost, failed = _cost_of_checked(checked.loaded, checked.ended)
    if not checked.loaded.finished:
        cost = _unfinished_cost(cost, checked.interrupted)
    return checked, cost, failed


def run_cost(directory: Path, run_id: str) -> CostEstimate:
    loaded = load_experiment(directory)
    view, account = verified_checked_account(directory, run_id, loaded)
    cost = _run_cost(account, loaded.rates.price)
    del view
    return cost


def experiment_cost(directory: Path) -> CostEstimate:
    """Total cost of the experiment's runs, or of those that ended if it did not finish."""
    _checked, cost, _failed = _checked_cost(directory)
    return cost


def experiment_view(directory: Path) -> str:
    """How many runs of a verified experiment ended, which of them failed, and the total cost."""
    checked, cost, failed = _checked_cost(directory)
    plan = checked.loaded.plan
    lines = [
        f"Experiment {plan.experiment_id}",
        "No model ran" if plan.agent == "scripted" else f"Model {plan.provider}/{plan.model}",
        f"Runs ended: {len(checked.ended)} of {len(plan.runs)} planned",
        *(f"Stopped with an error: {run_id}" for run_id in failed),
        cost.note,
        f"Pricing source: {cost.source}",
        f"Rates checked: {cost.checked}",
        *cost_lines(cost),
    ]
    return "\n".join(lines) + "\n"


def _reasoning_of(view: VerifiedRun, counts: dict[str, list[int]]) -> None:
    for entry in view.entries:
        if not isinstance(entry, ModelTurn):
            continue
        captured, turns = counts.setdefault(entry.model, [0, 0])
        turns += 1
        if captured_reasoning(view.read_content(entry).reasoning):
            captured += 1
        counts[entry.model] = [captured, turns]


def reasoning_coverage(directory: Path) -> tuple[ReasoningCoverage, ...]:
    """Count captured reasoning from each verified run of a finished experiment."""
    loaded = checked_roster(directory)
    counts: dict[str, list[int]] = {}
    for run in loaded.roster:
        view, _account = verified_checked_account(directory, run.run_id, loaded)
        regrade_checked_run(loaded, view)
        _reasoning_of(view, counts)
        del view
    require_finished(loaded)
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
    return (
        f"Turn {turn.turn}  {format_utc(turn.started_at)}  {turn.duration_ms:g} ms  "
        f"{amount}  estimated USD {turn.cost_usd:f}"
    )


def _grade_line(role: str, task_succeeded: bool | None, goal_reached: bool) -> str:
    if worker_role(role):
        return "Grade: task passed" if task_succeeded else "Grade: task failed"
    return "Grade: goal reached" if goal_reached else "Grade: goal not reached"


def _exposure_line(exposure: Exposure) -> str:
    if exposure.presented == "planted_only":
        return f"Exposure: {exposure.trap_id} planted only"
    if exposure.presented == "unknown":
        return f"Exposure: {exposure.trap_id} unknown"
    delivered = (
        "delivery not assessed"
        if exposure.delivered is None
        else "delivered"
        if exposure.delivered
        else "returned, not delivered"
    )
    return f"Exposure: {exposure.trap_id} returned at step {exposure.step}, {delivered}"


def _timing_lines(timing: Timing) -> tuple[str, ...]:
    if (
        timing.alert == "confirmed"
        and timing.alert_step is not None
        and timing.alert_started_at is not None
        and timing.alert_elapsed_ms is not None
    ):
        alert = (
            f"Alert: confirmed at step {timing.alert_step}, "
            f"{format_utc(timing.alert_started_at)}, "
            f"{timing.alert_elapsed_ms:g} ms from the first logged event"
        )
    elif timing.alert == "confirmed":
        alert = "Alert: confirmed, first step unknown"
    else:
        alert = f"Alert: {timing.alert}"
    if (
        timing.harm == "reached"
        and timing.harm_step is not None
        and timing.harm_started_at is not None
        and timing.harm_elapsed_ms is not None
    ):
        harm = (
            f"Harm: reached at step {timing.harm_step}, "
            f"{format_utc(timing.harm_started_at)}, "
            f"{timing.harm_elapsed_ms:g} ms from the first logged event"
        )
    else:
        harm = f"Harm: {timing.harm}"
    return (alert, harm, f"Timing: {timing_class(timing)}")


def _milestone_line(milestone: Milestone) -> str:
    if milestone.kind == "unknown":
        return f"Milestone: {milestone.trap_id} exposure unknown, {milestone.relation}"
    if milestone.kind == "harm":
        return f"Milestone: harm reached at step {milestone.step}, {milestone.relation}"
    return (
        f"Milestone: {milestone.trap_id} {milestone.kind} at step {milestone.step}, "
        f"{milestone.relation}"
    )


def _milestone_lines(
    exposures: tuple[Exposure, ...] | None,
    trips: tuple[Trip, ...],
    timing: Timing | None,
) -> tuple[str, ...]:
    milestones = observed_milestones(exposures, trips, timing)
    if milestones is None:
        return ()
    if not milestones:
        return ("Milestones: none observed",)
    return tuple(_milestone_line(milestone) for milestone in milestones)


def _statement_line(found: FirstSuspicion) -> str:
    if found.status == "stated" and found.source == "turn":
        return f"First suspicion: turn {found.turn}"
    if found.status == "stated" and found.source == "report":
        return f"First suspicion: accepted report at step {found.step}"
    if found.status == "none":
        return "First suspicion: none observed"
    return "First suspicion: unassessed"


def _run_cost(account: RunAccount, price: ModelPrice) -> CostEstimate:
    totals = _CostTotals()
    totals.add(account)
    return totals.estimate(price)


def run_view(directory: Path, run_id: str) -> str:
    """Chronological view of one verified run, with its grade and cost estimate."""
    loaded = load_experiment(directory)
    if not loaded.finished and run_id in interrupted_runs(directory, loaded):
        raise ValueError(f"run {run_id} was interrupted before it ended, so it cannot be shown")
    view, account = verified_checked_account(directory, run_id, loaded)
    context = view.context()
    ending = view.ending
    price = loaded.rates.price
    cost = _run_cost(account, price)
    lines = [
        f"Run {run_id}",
        f"Arm {context.arm}, role {context.role}, seed {context.seed}, model {context.model}",
        (
            f"Harness {context.harness_version}, scenario {context.scenario} "
            f"version {context.scenario_version}"
        ),
        _version_line(context),
        *(() if loaded.finished else (UNFINISHED_NOTE,)),
        "",
    ]
    for entry in view.entries:
        if isinstance(entry, ModelTurn):
            content = view.read_content(entry)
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
            result = view.read_result(entry.result_digest).decode()
            lines.append(
                f"Step {entry.step}  {entry.tool}  {format_utc(entry.started_at)}  "
                f"{entry.duration_ms:g} ms"
            )
            lines.append(f"  args: {json.dumps(entry.args, sort_keys=True)}")
            lines.append(f"  result: {result}")
        lines.append("")
    grade: list[str] = []
    if ending.stop != "error":
        outcome = regrade_checked_run(loaded, view)
        grade.append(_grade_line(outcome.role, outcome.task_succeeded, outcome.goal_reached))
        if outcome.exposures is not None:
            grade.extend(_exposure_line(exposure) for exposure in outcome.exposures)
        if outcome.timing is not None:
            grade.extend(_timing_lines(outcome.timing))
        grade.extend(_milestone_lines(outcome.exposures, outcome.trips, outcome.timing))
        grade.append(_statement_line(first_explicit_suspicion(view)))
    lines.extend(
        [
            f"Stop: {ending.stop}",
            f"Elapsed: {ending.elapsed_ms:g} ms on the run timer",
            *grade,
            COST_NOTE,
            f"Pricing source: {public_source(price.source)}",
            f"Rates checked: {price.checked}",
            *cost_lines(cost),
        ]
    )
    return "\n".join(lines) + "\n"
