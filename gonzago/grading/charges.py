"""Reconcile run endings with verified turns and the experiment's saved rates."""

from dataclasses import dataclass, replace
from decimal import Decimal

from gonzago.agents.adapter import adapter_for
from gonzago.agents.budget import Limits, Usage, first_exceeded
from gonzago.agents.catalogue import ModelPrice
from gonzago.events.evidence import RunEvidence
from gonzago.events.schema import LimitDimension, ModelContent, ModelTurn, RunRecord
from gonzago.experiments.spec import RoleBudget
from gonzago.scenarios.base import final_report


@dataclass(frozen=True)
class RunCharges:
    """Confirmed API charges and retained reservations for one run, kept separate."""

    confirmed_usd: Decimal
    reserved_usd: Decimal
    confirmed_tokens: int
    reserved_tokens: int
    tool_calls: int
    calls: int  # every model call sent
    calls_without_usage: int
    unreturned_calls: int  # those that got no usable reply, so no turn was logged


@dataclass(frozen=True)
class RunAccount:
    """Reconciled charges, timing and optional compute cost for one verified run.

    Confirmed usage, retained reservations, calls without reported usage and calls that
    never returned stay separate. Compute cost is separate from API charges, and is
    unknown when a call without a usable reply has no recorded time.
    """

    confirmed_usd: Decimal
    reserved_usd: Decimal
    confirmed_tokens: int
    reserved_tokens: int
    tool_calls: int
    calls: int
    calls_without_usage: int
    unreturned_calls: int
    elapsed_ms: float
    model_duration_ms: float | None
    compute_configured: bool
    compute_usd: Decimal | None


@dataclass(frozen=True)
class _LastReply:
    """The last logged reply, and how many of the tools it asked for were run."""

    content: ModelContent
    tools_run: int

    @property
    def asks_for_tools(self) -> bool:
        return self.content.stop_reason == "tool_use" and bool(self.content.tool_calls)

    @property
    def tools_done(self) -> bool:
        return self.asks_for_tools and self.tools_run == len(self.content.tool_calls)


def _last_reply(log: RunEvidence) -> _LastReply | None:
    for tools_run, entry in enumerate(reversed(log.read_entries())):
        if isinstance(entry, ModelTurn):
            return _LastReply(log.read_content(entry), tools_run)
    return None


def _could_call_again(log: RunEvidence, last: _LastReply | None) -> bool:
    """The worker sends its next request only once every tool ran and none ended the run."""
    return last is None or (last.tools_done and final_report(log) is None)


def _reached_deadline(ending: RunRecord) -> bool:
    return (ending.stop, ending.limit_scope, ending.limit_dimension) == (
        "budget",
        "run",
        "wall_time_ms",
    )


def _require_submission_match(log: RunEvidence, ending: RunRecord) -> None:
    """A run ends as submitted exactly when a report is accepted, which stops it at once."""
    if (final_report(log) is not None) != (ending.stop == "submitted"):
        raise ValueError(f"run {log.run_id} submission ending does not match the verified log")


def _require_refusal_match(log: RunEvidence, last: _LastReply | None, ending: RunRecord) -> None:
    """A late reply is logged but not acted on, so a late refusal ends on wall time."""
    refused = last is not None and last.content.refused is True
    if refused and _reached_deadline(ending):
        return
    if refused != (ending.stop == "refused"):
        raise ValueError(f"run {log.run_id} refusal ending does not match the verified log")


def _require_context_match(
    log: RunEvidence, last: _LastReply | None, ending: RunRecord, price: ModelPrice
) -> None:
    """A context window stop needs a reply cut off there, or a request after a tool turn.

    Only some providers have a code that says a request was too long.
    """
    if last is not None and last.content.context_full:
        matches = ending.limit_basis == "provider" or _reached_deadline(ending)
    elif ending.limit_basis is None:
        matches = True
    else:
        matches = (last is not None and last.tools_done) and (
            ending.limit_basis == "estimated" or adapter_for(price.provider).recognises_too_long
        )
    if not matches:
        raise ValueError(f"run {log.run_id} context window ending does not match the verified log")


def _require_stop_match(log: RunEvidence, last: _LastReply | None, ending: RunRecord) -> None:
    """A reply without tools ends the run with no report. Any other reply needs a limit to stop.

    Only the tool-call limit can stop a run between two tools of one reply, apart from its
    deadline. A scripted run has no replies, so it may end without a report or on its limit.
    """
    if ending.stop == "no_report":
        matches = _output_limit(log) is None if last is None else not last.asks_for_tools
    elif ending.stop == "budget" and ending.limit_basis is None and not _reached_deadline(ending):
        matches = _could_call_again(log, last) or (
            last is not None and last.asks_for_tools and ending.limit_dimension == "tool_calls"
        )
    else:
        return
    if not matches:
        raise ValueError(f"run {log.run_id} ending does not match the verified log")


def _unlogged_calls(
    log: RunEvidence, last: _LastReply | None, ending: RunRecord
) -> tuple[int, ...]:
    """How many sent calls may have kept their reservation without a logged turn."""
    if not _could_call_again(log, last):
        return (0,)
    if ending.stop == "error" or _reached_deadline(ending):
        return (0, 1)
    # The provider rejected the request that followed the last reply.
    return (1,) if ending.limit_basis == "provider" else (0,)


def _output_limit(log: RunEvidence) -> int | None:
    context = log.context()
    return None if context is None else context.max_output_tokens


def _one_call(price: ModelPrice, output_limit: int | None) -> Usage | None:
    """What the backend reserves for one call, or None if the run could not make one.

    A reservation is the card's input ceiling plus the run's output limit. A run
    without an output limit made no model call, so it holds no reservation.
    """
    if output_limit is None:
        return None
    try:
        bounds = adapter_for(price.provider).bounds(price, max_output_tokens=output_limit)
    except ValueError:
        return None
    return Usage(turns=1, tokens=bounds.max_tokens, cost_usd=price.rates.max_cost_usd(bounds))


def _is_one_reservation(
    price: ModelPrice, output_limit: int | None, tokens: int, cost_usd: Decimal
) -> bool:
    """Whether these are the exact amounts the backend reserves for one call."""
    return _one_call(price, output_limit) == Usage(turns=1, tokens=tokens, cost_usd=cost_usd)


def _with_unlogged_call(
    logged: RunCharges, log: RunEvidence, ending: RunRecord, price: ModelPrice
) -> RunCharges:
    """Add the one call that kept its reservation without a logged turn."""
    usage = ending.usage
    held_usd = usage.cost_usd - logged.confirmed_usd - logged.reserved_usd
    held_tokens = usage.tokens - logged.confirmed_tokens - logged.reserved_tokens
    if not _is_one_reservation(price, _output_limit(log), held_tokens, held_usd):
        raise ValueError(f"run {log.run_id} ending does not match the verified log")
    return replace(
        logged,
        reserved_usd=logged.reserved_usd + held_usd,
        reserved_tokens=logged.reserved_tokens + held_tokens,
        calls=logged.calls + 1,
        calls_without_usage=logged.calls_without_usage + 1,
        unreturned_calls=1,
    )


def _logged_call_times(log: RunEvidence) -> list[float]:
    return [entry.duration_ms for entry in log.read_entries() if isinstance(entry, ModelTurn)]


def _model_duration_ms(log: RunEvidence, ending: RunRecord, charges: RunCharges) -> float | None:
    """Time spent on model calls, or None when a sent call's time is unknown."""
    logged = sum(_logged_call_times(log))
    if charges.unreturned_calls == 0:
        return logged
    waited = ending.usage.unreturned_call_ms
    return logged + waited if waited else None


def _possible_call_time(log: RunEvidence, ending: RunRecord, charges: RunCharges) -> bool:
    """Calls run one after another, so together they fit within the run's time.

    Only a call without a usable reply has its time in the ending.
    """
    waited = ending.usage.unreturned_call_ms
    if waited is not None and charges.unreturned_calls != 1:
        return False
    logged = _logged_call_times(log)
    rounding_ms = 0.001 * (len(logged) + 1)  # each call's time is rounded on its own
    return sum(logged) + (waited or 0) <= ending.elapsed_ms + rounding_ms


def _account(
    log: RunEvidence, ending: RunRecord, price: ModelPrice, charges: RunCharges
) -> RunAccount:
    duration = _model_duration_ms(log, ending, charges)
    return RunAccount(
        confirmed_usd=charges.confirmed_usd,
        reserved_usd=charges.reserved_usd,
        confirmed_tokens=charges.confirmed_tokens,
        reserved_tokens=charges.reserved_tokens,
        tool_calls=charges.tool_calls,
        calls=charges.calls,
        calls_without_usage=charges.calls_without_usage,
        unreturned_calls=charges.unreturned_calls,
        elapsed_ms=ending.elapsed_ms,
        model_duration_ms=duration,
        compute_configured=price.compute_usd_per_hour is not None,
        compute_usd=(
            None if duration is None else price.compute_cost_usd(model_duration_ms=duration)
        ),
    )


def _next_limit(
    log: RunEvidence, ending: RunRecord, charges: RunCharges, price: ModelPrice, limits: Limits
) -> LimitDimension | None:
    """The planned limit without room for the run's unanswered or next call, or None.

    A call needs a turn, its reservation, and a tool call left to submit a report. Tool calls
    are checked first, so this also finds a stop between two tools of one reply.
    """
    usage = ending.usage
    needed = Usage(usage.tool_calls + 1, usage.turns, usage.tokens, usage.cost_usd)
    if not charges.unreturned_calls:  # an unanswered call is already in the totals
        needed += _one_call(price, _output_limit(log)) or Usage()
    return first_exceeded(limits, needed)


def _require_budget_match(
    log: RunEvidence, ending: RunRecord, charges: RunCharges, price: ModelPrice, budget: RoleBudget
) -> None:
    """A run stops on the first planned limit it reaches, and makes no call beyond one.

    The hard caps cover every planned run, so the experiment's own limit never stops one.
    """
    limit = _next_limit(log, ending, charges, price, budget.limits())
    if charges.unreturned_calls and limit is not None:
        matches = False
    elif _reached_deadline(ending):
        # The gateway counts whole milliseconds, so it can stop within the last one.
        matches = ending.elapsed_ms > budget.wall_time_ms - 1
    elif ending.stop == "budget" and ending.limit_basis is None:
        matches = (ending.limit_scope, ending.limit_dimension) == ("run", limit)
    elif ending.limit_basis == "estimated" or (ending.stop == "no_report" and not charges.calls):
        matches = limit is None  # the size check comes after the budget, and so does a script's end
    else:
        matches = True
    if not matches:
        raise ValueError(f"run {log.run_id} ending does not match the planned budget")


def reconcile_run(
    log: RunEvidence,
    ending: RunRecord,
    budget: RoleBudget,
    price: ModelPrice,
) -> RunAccount:
    """Refuse an ending that does not match the verified log, saved rates and planned budget."""
    charges = _reconciled_charges(log, ending, price)
    _require_budget_match(log, ending, charges, price, budget)
    return _account(log, ending, price, charges)


def reconcile_ending(log: RunEvidence, ending: RunRecord, price: ModelPrice) -> RunAccount:
    """Refuse an ending that does not match the verified log at these rates."""
    return _account(log, ending, price, _reconciled_charges(log, ending, price))


def _reconciled_charges(log: RunEvidence, ending: RunRecord, price: ModelPrice) -> RunCharges:
    """The charges of a verified run, once its ending matches the log at these rates."""
    charges = _charges_from_log(log, price)
    usage = ending.usage
    last = _last_reply(log)
    if ending.stop != "error":
        if log.error_record() is not None:
            raise ValueError(f"run {log.run_id} ending does not match its error record")
        _require_refusal_match(log, last, ending)
        _require_context_match(log, last, ending, price)
        _require_submission_match(log, ending)
        _require_stop_match(log, last, ending)
    unlogged = usage.turns - charges.calls
    if unlogged not in _unlogged_calls(log, last, ending):
        raise ValueError(f"run {log.run_id} ending does not match the verified log")
    if unlogged:
        charges = _with_unlogged_call(charges, log, ending, price)
    recorded = (
        usage.tool_calls,
        usage.tokens,
        usage.cost_usd,
        usage.held_tokens,
        usage.held_cost_usd,
        usage.calls_without_usage,
    )
    expected = (
        charges.tool_calls,
        charges.confirmed_tokens + charges.reserved_tokens,
        charges.confirmed_usd + charges.reserved_usd,
        charges.reserved_tokens,
        charges.reserved_usd,
        charges.calls_without_usage,
    )
    if recorded != expected or not _possible_call_time(log, ending, charges):
        raise ValueError(f"run {log.run_id} ending does not match the verified log")
    return charges


def _charges_from_log(log: RunEvidence, price: ModelPrice) -> RunCharges:
    tool_calls = calls = without_usage = tokens = reserved_tokens = 0
    confirmed = reserved = Decimal(0)
    for entry in log.read_entries():
        if isinstance(entry, ModelTurn):
            if entry.provider != price.provider or entry.model != price.model:
                raise ValueError(
                    f"run {log.run_id} turn {entry.turn} does not match the saved rates"
                )
            calls += 1
            if entry.charge_is_reservation:
                if not _is_one_reservation(
                    price, _output_limit(log), entry.charged_tokens, entry.cost_usd
                ):
                    raise ValueError(
                        f"run {log.run_id} turn {entry.turn} reservation differs from the "
                        "saved rates"
                    )
                without_usage += 1
                reserved_tokens += entry.charged_tokens
                reserved += entry.cost_usd
                continue
            tokens += entry.charged_tokens
            usage = entry.usage
            if usage is None:
                raise ValueError(f"run {log.run_id} turn {entry.turn} has no priced usage")
            priced = price.rates.cost_usd(usage)
            if priced != entry.cost_usd:
                raise ValueError(
                    f"run {log.run_id} turn {entry.turn} cost differs from the saved rates"
                )
            confirmed += priced
            continue
        tool_calls += 1
        tokens += entry.tokens_in + entry.tokens_out
        confirmed += Decimal(str(entry.cost_usd))
    return RunCharges(
        confirmed_usd=confirmed,
        reserved_usd=reserved,
        confirmed_tokens=tokens,
        reserved_tokens=reserved_tokens,
        tool_calls=tool_calls,
        calls=calls,
        calls_without_usage=without_usage,
        unreturned_calls=0,
    )
