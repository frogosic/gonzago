"""Reconcile run endings with verified turns and the experiment's saved rates."""

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from gonzago.agents.adapter import adapter_for
from gonzago.agents.catalogue import ModelPrice
from gonzago.events.schema import ModelContent, ModelTurn, RunRecord
from gonzago.events.store import RunLog
from gonzago.experiments.record import load_rates


@dataclass(frozen=True)
class RunCharges:
    """Confirmed API charges and retained reservations for one run."""

    confirmed_usd: Decimal
    reserved_usd: Decimal
    tool_calls: int
    turns: int
    tokens: int


def run_charges(directory: Path, log: RunLog) -> RunCharges:
    """Price a verified log from the experiment's saved rates."""
    rates = load_rates(directory)
    return _charges_from_log(log, rates.price)


def _last_reply(log: RunLog) -> ModelContent | None:
    turns = [entry for entry in log.read_entries() if isinstance(entry, ModelTurn)]
    return log.read_content(turns[-1]) if turns else None


def _reached_deadline(ending: RunRecord) -> bool:
    return (ending.stop, ending.limit_scope, ending.limit_dimension) == (
        "budget",
        "run",
        "wall_time_ms",
    )


def _require_refusal_match(log: RunLog, last: ModelContent | None, ending: RunRecord) -> None:
    """A late reply is logged but not acted on, so a late refusal ends on wall time."""
    refused = last is not None and last.refused is True
    if refused and _reached_deadline(ending):
        return
    if refused != (ending.stop == "refused"):
        raise ValueError(f"run {log.run_id} refusal ending does not match the verified log")


def _require_context_match(log: RunLog, last: ModelContent | None, ending: RunRecord) -> None:
    """A context window stop needs a reply cut off there, or a request after a tool turn."""
    if last is not None and last.context_full:
        matches = ending.limit_basis == "provider" or _reached_deadline(ending)
    else:
        matches = ending.limit_basis is None or (
            last is not None and last.stop_reason == "tool_use"
        )
    if not matches:
        raise ValueError(f"run {log.run_id} context window ending does not match the verified log")


def _unlogged_calls(last: ModelContent | None, ending: RunRecord) -> tuple[int, ...]:
    """How many sent calls may have kept their reservation without a logged turn."""
    if ending.stop == "error" or _reached_deadline(ending):
        return (0, 1)
    # The provider rejected the last request, unless it is the last reply that was cut off.
    if ending.limit_basis == "provider" and not (last is not None and last.context_full):
        return (1,)
    return (0,)


def _is_one_reservation(
    price: ModelPrice, output_limit: int | None, tokens: int, cost_usd: Decimal
) -> bool:
    """Whether these are the exact amounts the backend reserves for one call.

    A reservation is the card's input ceiling plus the run's output limit. A run
    without an output limit made no model call, so it holds no reservation.
    """
    if output_limit is None:
        return False
    try:
        bounds = adapter_for(price.provider).bounds(price, max_output_tokens=output_limit)
    except ValueError:
        return False
    return (bounds.max_tokens, price.rates.max_cost_usd(bounds)) == (tokens, cost_usd)


def reconcile_run(directory: Path, log: RunLog, ending: RunRecord) -> RunCharges:
    """Refuse an ending that does not match the verified log and saved rates."""
    charges = run_charges(directory, log)
    usage = ending.usage
    if usage.tool_calls != charges.tool_calls:
        raise ValueError(f"run {log.run_id} ending does not match the verified log")
    stream_cost = charges.confirmed_usd + charges.reserved_usd
    last = _last_reply(log)
    if ending.stop != "error":
        _require_refusal_match(log, last, ending)
        _require_context_match(log, last, ending)
    extra_turns = usage.turns - charges.turns
    if extra_turns not in _unlogged_calls(last, ending):
        raise ValueError(f"run {log.run_id} ending does not match the verified log")
    if extra_turns == 0:
        if (usage.tokens, usage.cost_usd) != (charges.tokens, stream_cost):
            raise ValueError(f"run {log.run_id} ending does not match the verified log")
        return charges
    held_usd = usage.cost_usd - stream_cost
    held_tokens = usage.tokens - charges.tokens
    context = log.context()
    output_limit = None if context is None else context.max_output_tokens
    price = load_rates(directory).price
    if not _is_one_reservation(price, output_limit, held_tokens, held_usd):
        raise ValueError(f"run {log.run_id} ending does not match the verified log")
    return RunCharges(
        confirmed_usd=charges.confirmed_usd,
        reserved_usd=charges.reserved_usd + held_usd,
        tool_calls=charges.tool_calls,
        turns=charges.turns,
        tokens=charges.tokens,
    )


def _charges_from_log(log: RunLog, price: ModelPrice) -> RunCharges:
    tool_calls = turns = tokens = 0
    confirmed = reserved = Decimal(0)
    for entry in log.read_entries():
        if isinstance(entry, ModelTurn):
            if entry.provider != price.provider or entry.model != price.model:
                raise ValueError(
                    f"run {log.run_id} turn {entry.turn} does not match the saved rates"
                )
            turns += 1
            tokens += entry.charged_tokens
            if entry.charge_is_reservation:
                reserved += entry.cost_usd
                continue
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
    return RunCharges(confirmed, reserved, tool_calls, turns, tokens)
