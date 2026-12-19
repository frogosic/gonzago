"""One timed, budgeted provider attempt at a time for a sequential run."""

from collections.abc import Callable
from dataclasses import dataclass

from gonzago.agents.budget import BudgetExceeded, ExperimentBudget, Usage
from gonzago.agents.catalogue import ModelPrice
from gonzago.agents.pricing import CallBounds, TokenUsage
from gonzago.agents.timer import RunTimer
from gonzago.sandbox.clock import Clock


@dataclass(frozen=True)
class Reply[T]:
    content: T
    usage: TokenUsage | None


@dataclass(frozen=True)
class ModelCall[T]:
    reply: Reply[T]
    charge: Usage
    started_at: float
    duration_ms: float


class LateReply[T = object](BudgetExceeded):
    """Keep the reply for logging, but do not pass it to the runner for action."""

    def __init__(self, call: ModelCall[T]) -> None:
        super().__init__("run", "wall_time_ms")
        self.call = call


@dataclass(frozen=True)
class RunGateway:
    run_id: str
    budget: ExperimentBudget
    timer: RunTimer
    clock: Clock
    model: ModelPrice

    def call[T](self, bounds: CallBounds, send: Callable[[str, float], Reply[T]]) -> ModelCall[T]:
        """The trusted adapter sends once with the given model ID and timeout in seconds."""
        self.timer.remaining_seconds()
        receipt = self.budget.reserve(self.run_id, bounds, self.model.rates)
        try:
            started_at = self.clock.wall()
            start = self.clock.monotonic()
            timeout = self.timer.remaining_seconds()
        except BaseException:
            self.budget.cancel_before_dispatch(receipt)
            raise

        actual = None
        try:
            reply = send(self.model.model, timeout)
            actual = reply.usage
            duration_ms = round((self.clock.monotonic() - start) * 1000, 3)
        finally:
            # A failed request might still be billed. Never retry or refund it here.
            charge = self.budget.settle(receipt, actual)

        call = ModelCall(reply, charge, started_at, duration_ms)
        try:
            self.timer.remaining_seconds()
        except BudgetExceeded as error:
            raise LateReply(call) from error
        return call
