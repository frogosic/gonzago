"""In-process run and experiment limits for the model gateway."""

from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from threading import Lock
from typing import Literal

from pydantic import BaseModel, ConfigDict

from gonzago.agents.pricing import CallBounds, Count, PriceCard, Rate, TokenUsage
from gonzago.events.schema import LimitDimension


class Limits(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tool_calls: Count
    turns: Count
    tokens: Count
    cost_usd: Rate


@dataclass(frozen=True)
class Usage:
    """Committed usage plus any outstanding reservations."""

    tool_calls: int = 0
    turns: int = 0
    tokens: int = 0
    cost_usd: Decimal = Decimal(0)

    def __add__(self, other: Usage) -> Usage:
        with localcontext(Context(prec=40)):
            return Usage(
                self.tool_calls + other.tool_calls,
                self.turns + other.turns,
                self.tokens + other.tokens,
                self.cost_usd + other.cost_usd,
            )


@dataclass(frozen=True)
class Held:
    """Reservations kept for calls whose real usage is unknown. `Usage` includes them too."""

    calls: int = 0
    tokens: int = 0
    cost_usd: Decimal = Decimal(0)
    # How long the call that got no usable reply took. Such a call always ends its run.
    unreturned_ms: float | None = None


class UnpricedUsage(ValueError):
    """The provider reported usage the price card cannot bill."""


class ReservationExceeded(RuntimeError):
    """The experiment stopped, but the actual charge is available for logging."""

    def __init__(self, charge: Usage) -> None:
        super().__init__("model usage exceeded its reservation")
        self.charge = charge


class BudgetExceeded(RuntimeError):
    def __init__(self, scope: Literal["run", "experiment"], dimension: LimitDimension) -> None:
        self.scope: Literal["run", "experiment"] = scope
        self.dimension: LimitDimension = dimension
        super().__init__(f"{scope} limit exceeded: {dimension}")


_DIMENSIONS: tuple[LimitDimension, ...] = ("tool_calls", "turns", "tokens", "cost_usd")


def first_exceeded(limits: Limits, usage: Limits | Usage) -> LimitDimension | None:
    """The limit that stops this usage, in the order the limits are checked."""
    for dimension in _DIMENSIONS:
        if getattr(usage, dimension) > getattr(limits, dimension):
            return dimension
    return None


def _check(scope: Literal["run", "experiment"], limits: Limits, usage: Limits | Usage) -> None:
    dimension = first_exceeded(limits, usage)
    if dimension is not None:
        raise BudgetExceeded(scope, dimension)


@dataclass(frozen=True, eq=False)
class Reservation:
    """Identity-bound receipt for one model call, settled exactly once."""

    run_id: str
    bounds: CallBounds
    prices: PriceCard
    reserved: Usage


class ExperimentBudget:
    """All runs share one lock so a check and its charge cannot race."""

    def __init__(self, *, per_run: Limits, experiment: Limits) -> None:
        self._per_run = per_run
        self._experiment = experiment
        self._limits: dict[str, Limits] = {}
        self._runs: dict[str, Usage] = {}
        self._held: dict[str, Held] = {}
        self._total = Usage()
        self._pending: set[Reservation] = set()
        self._blocked = False
        self._lock = Lock()

    def start_run(self, run_id: str, limits: Limits) -> None:
        """An experiment may lower a run's limits but cannot raise the hard caps."""
        with self._lock:
            if run_id in self._runs:
                raise ValueError(f"run already started: {run_id}")
            _check("run", self._per_run, limits)
            _check("experiment", self._experiment, limits)
            self._limits[run_id] = limits
            self._runs[run_id] = Usage()
            self._held[run_id] = Held()

    def usage(self, run_id: str | None = None) -> Usage:
        with self._lock:
            return self._total if run_id is None else self._runs[run_id]

    def held(self, run_id: str) -> Held:
        """The part of a run's usage that is a reservation, not a reported charge."""
        with self._lock:
            return self._held[run_id]

    def run_limits(self, run_id: str) -> Limits:
        """The worker's configured limits, independent of shared experiment capacity."""
        with self._lock:
            return self._limits[run_id]

    def check_worker_capacity(self, run_id: str) -> None:
        """A worker needs another turn and a tool slot to submit a report."""
        with self._lock:
            minimum = Usage(turns=1, tool_calls=1)
            _check("run", self._limits[run_id], self._runs[run_id] + minimum)
            _check("experiment", self._experiment, self._total + minimum)

    def _charge(self, run_id: str, charge: Usage) -> None:
        if self._blocked:
            raise RuntimeError("experiment stopped: model usage exceeded its reservation")
        run = self._runs[run_id] + charge
        total = self._total + charge
        _check("run", self._limits[run_id], run)
        _check("experiment", self._experiment, total)
        self._runs[run_id] = run
        self._total = total

    def count_tool_call(self, run_id: str) -> None:
        """Charge before dispatch, including calls that the tool rejects."""
        with self._lock:
            self._charge(run_id, Usage(tool_calls=1))

    def reserve(self, run_id: str, bounds: CallBounds, prices: PriceCard) -> Reservation:
        charge = Usage(turns=1, tokens=bounds.max_tokens, cost_usd=prices.max_cost_usd(bounds))
        receipt = Reservation(run_id, bounds, prices, charge)
        with self._lock:
            self._charge(run_id, charge)
            self._pending.add(receipt)
        return receipt

    def cancel_before_dispatch(self, receipt: Reservation) -> None:
        """Undo a pending reservation only if no provider call was attempted."""
        with self._lock:
            if receipt not in self._pending:
                raise ValueError("unknown or already settled reservation")
            self._pending.remove(receipt)
            refund = Usage(
                turns=-1,
                tokens=-receipt.reserved.tokens,
                cost_usd=receipt.reserved.cost_usd.copy_negate(),
            )
            self._runs[receipt.run_id] += refund
            self._total += refund

    def _hold(self, receipt: Reservation, unreturned_ms: float | None) -> None:
        held = self._held[receipt.run_id]
        self._held[receipt.run_id] = Held(
            calls=held.calls + 1,
            tokens=held.tokens + receipt.reserved.tokens,
            cost_usd=held.cost_usd + receipt.reserved.cost_usd,
            unreturned_ms=unreturned_ms,
        )

    def settle(
        self,
        receipt: Reservation,
        actual: TokenUsage | None,
        *,
        unreturned_ms: float | None = None,
    ) -> Usage:
        """Return the call charge. Unknown usage consumes the full reservation.

        `unreturned_ms` is how long a call without a usable reply took.
        """
        with self._lock, localcontext(Context(prec=40)):
            if receipt not in self._pending:
                raise ValueError("unknown or already settled reservation")
            self._pending.remove(receipt)
            if actual is None:
                self._hold(receipt, unreturned_ms)
                return receipt.reserved

            bounds = receipt.bounds
            tokens = actual.prompt_tokens + actual.output
            try:
                cost = receipt.prices.cost_usd(actual)
            except ValueError as error:
                self._blocked = True
                self._hold(receipt, None)
                raise UnpricedUsage(str(error)) from error
            adjustment = Usage(
                tokens=tokens - receipt.reserved.tokens,
                cost_usd=cost - receipt.reserved.cost_usd,
            )
            self._runs[receipt.run_id] += adjustment
            self._total += adjustment
            charge = Usage(turns=1, tokens=tokens, cost_usd=cost)
            if (
                actual.prompt_tokens > bounds.max_prompt_tokens
                or actual.output > bounds.max_output_tokens
                or adjustment.cost_usd > 0
                or any(
                    getattr(actual, category) and category not in bounds.cache_categories
                    for category in ("cache_read", "cache_write_5m", "cache_write_1h")
                )
            ):
                self._blocked = True
                raise ReservationExceeded(charge)
            return charge
