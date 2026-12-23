"""One timed, budgeted provider attempt at a time for a sequential run."""

from collections.abc import Callable
from dataclasses import dataclass

import httpx2

from gonzago.agents.budget import (
    BudgetExceeded,
    ExperimentBudget,
    ReservationExceeded,
    UnpricedUsage,
    Usage,
)
from gonzago.agents.catalogue import ModelPrice
from gonzago.agents.pricing import CallBounds, TokenUsage
from gonzago.agents.timer import RunTimer
from gonzago.agents.transport import Deadline, NotSent
from gonzago.events.schema import ModelContent, ModelTurn, Role
from gonzago.events.store import RunLog, digest
from gonzago.sandbox.clock import Clock


@dataclass(frozen=True)
class Reply:
    content: ModelContent
    usage: TokenUsage | None


@dataclass(frozen=True)
class ModelCall:
    reply: Reply
    charge: Usage
    started_at: float
    duration_ms: float


class UndispatchedRequest(ValueError):
    """The provider was not called. The reservation is cancelled."""


class LateReply(BudgetExceeded):
    """The reply was recorded but must not be acted on."""

    def __init__(self, call: ModelCall) -> None:
        super().__init__("run", "wall_time_ms")
        self.call = call


def _caused_by(error: BaseException, kind: type[BaseException]) -> bool:
    """Provider SDKs wrap transport errors, so check the whole chain of causes."""
    cause: BaseException | None = error
    while cause is not None:
        if isinstance(cause, kind):
            return True
        cause = cause.__cause__
    return False


@dataclass(frozen=True)
class RunGateway:
    log: RunLog
    role: Role
    budget: ExperimentBudget
    timer: RunTimer
    clock: Clock
    model: ModelPrice

    def call(self, bounds: CallBounds, send: Callable[[str, Deadline], Reply]) -> ModelCall:
        """The trusted adapter sends once with the given model ID, before the deadline."""
        self.timer.remaining_seconds()
        previous = self.log.head
        receipt = self.budget.reserve(self.log.run_id, bounds, self.model.rates)
        try:
            started_at = self.clock.wall()
            start = self.clock.monotonic()
            self.timer.remaining_seconds()
        except BaseException:
            self.budget.cancel_before_dispatch(receipt)
            raise

        try:
            reply = send(self.model.model, Deadline(self.timer.remaining_ms))
            duration_ms = round((self.clock.monotonic() - start) * 1000, 3)
        except UndispatchedRequest:
            self.budget.cancel_before_dispatch(receipt)
            raise
        except BaseException as error:
            if _caused_by(error, NotSent):
                self.budget.cancel_before_dispatch(receipt)
                raise BudgetExceeded("run", "wall_time_ms") from error
            # A failed request might still be billed. Never retry or refund it here.
            self.budget.settle(receipt, None)
            # The server took the request but its reply did not finish in time.
            if _caused_by(error, httpx2.ReadTimeout) and self.timer.remaining_ms() == 0:
                raise BudgetExceeded("run", "wall_time_ms") from error
            raise

        try:
            charge = self.budget.settle(receipt, reply.usage)
        except ReservationExceeded as error:
            self._record(ModelCall(reply, error.charge, started_at, duration_ms), previous)
            raise
        except UnpricedUsage:
            held = ModelCall(reply, receipt.reserved, started_at, duration_ms)
            self._record(held, previous, unpriced=True)
            raise
        call = ModelCall(reply, charge, started_at, duration_ms)
        self._record(call, previous)
        try:
            self.timer.remaining_seconds()
        except BudgetExceeded as error:
            raise LateReply(call) from error
        return call

    def _record(self, call: ModelCall, previous: str, *, unpriced: bool = False) -> None:
        data = call.reply.content.model_dump_json().encode()
        turn = ModelTurn(
            run_id=self.log.run_id,
            turn=self.log.next_turn,
            started_at=call.started_at,
            duration_ms=call.duration_ms,
            role=self.role,
            provider=self.model.provider,
            model=self.model.model,
            result_digest=digest(data),
            usage=call.reply.usage,
            charged_tokens=call.charge.tokens,
            cost_usd=call.charge.cost_usd,
            unpriced_usage=unpriced,
            prev_hash=previous,
        )
        self.log.append(turn, data)
