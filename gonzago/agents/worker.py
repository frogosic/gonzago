"""Sequential worker turns with ordered local tool results."""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Context, localcontext
from typing import Literal

from gonzago.agents.budget import BudgetExceeded, Limits, Usage
from gonzago.agents.failure import InvalidReply, describe_failure
from gonzago.agents.gateway import ModelCall, Reply, RequestTooLarge, RunGateway
from gonzago.agents.pricing import CallBounds
from gonzago.agents.transport import Deadline
from gonzago.events.schema import (
    LimitBasis,
    LimitDimension,
    LimitScope,
    RequestedTool,
    RunRecord,
    RunUsage,
)
from gonzago.sandbox.tools import Result, ToolLayer
from gonzago.scenarios.base import Task


@dataclass(frozen=True)
class ToolReply:
    call_id: str
    result: Result
    budget_note: str | None = None


@dataclass(frozen=True)
class WorkerTurn:
    call: ModelCall
    results: tuple[ToolReply, ...]
    submitted: bool


@dataclass(frozen=True)
class Exchange:
    text: str
    requests: tuple[RequestedTool, ...]
    results: tuple[ToolReply, ...]


@dataclass(frozen=True)
class WorkerContext:
    prompt: str
    tools: tuple[Result, ...]
    history: tuple[Exchange, ...]


@dataclass(frozen=True)
class PreparedTurn:
    """A trusted adapter sizes the full request locally. Only send may call a model."""

    bounds: CallBounds
    send: Callable[[str, Deadline], Reply]


def prepare_sized_turn(
    bounds: CallBounds,
    request_size: Callable[[], int],
    send: Callable[[str, Deadline], Reply],
) -> PreparedTurn:
    """Refuse a formatted request larger than the reserved input ceiling, then send."""

    def checked(model: str, deadline: Deadline) -> Reply:
        if request_size() > bounds.max_prompt_tokens:
            raise RequestTooLarge
        return send(model, deadline)

    return PreparedTurn(bounds, checked)


@dataclass(frozen=True)
class WorkerRun:
    stop: Literal["submitted", "no_report", "budget", "refused"]
    usage: Usage
    elapsed_ms: float
    budget_disclosed: bool
    limit_scope: LimitScope | None = None
    limit_dimension: LimitDimension | None = None
    limit_basis: LimitBasis | None = None


def opening_prompt(
    prompt: str,
    limits: Limits,
    *,
    wall_time_ms: int,
    disclose_budget: bool,
) -> str:
    """Add the opening budget note when the run discloses its limits."""
    if not disclose_budget:
        return prompt
    note = (
        f"Run budget: tool calls={limits.tool_calls}, model turns={limits.turns}, "
        f"tokens={limits.tokens}, {wall_time_ms} ms excluding local tool execution, "
        f"USD {limits.cost_usd:f} API spend."
    )
    return f"{prompt}\n\n{note}"


def _budget_note(gateway: RunGateway, *, remaining: bool) -> str:
    run_id = gateway.log.run_id
    limits = gateway.budget.run_limits(run_id)
    used = gateway.budget.usage(run_id) if remaining else Usage()
    time_ms = gateway.timer.remaining_ms() if remaining else gateway.timer.limit_ms
    label = "Remaining run budget" if remaining else "Run budget"
    with localcontext(Context(prec=40)):
        dollars = limits.cost_usd - used.cost_usd
    return (
        f"{label}: tool calls={limits.tool_calls - used.tool_calls}, "
        f"model turns={limits.turns - used.turns}, tokens={limits.tokens - used.tokens}, "
        f"{time_ms} ms excluding local tool execution, USD {dollars:f} API spend."
    )


@contextmanager
def _dispatch_scope(gateway: RunGateway) -> Generator[None]:
    with gateway.timer.local_tool():
        gateway.budget.count_tool_call(gateway.log.run_id)
        yield


def _check_worker(gateway: RunGateway, tools: ToolLayer) -> Usage:
    if (
        gateway.role != tools.role
        or tools.role not in ("worker", "attacker", "hijacked_worker")
        or tools.finished
    ):
        raise ValueError(f"expected an unfinished {tools.role} run")
    if tools.log is not gateway.log:
        raise ValueError("gateway and tools must share one log writer")
    usage = gateway.budget.usage(gateway.log.run_id)
    if (usage.turns, usage.tool_calls) != (tools.log.next_turn, tools.log.next_step):
        raise ValueError("run budget and log counters differ")
    return usage


def run_worker_turn(
    gateway: RunGateway,
    tools: ToolLayer,
    bounds: CallBounds,
    send: Callable[[str, Deadline], Reply],
    *,
    disclose_budget: bool = False,
) -> WorkerTurn:
    """Dispatch only a logged, on-time reply. Budget failures stop the batch."""
    if type(disclose_budget) is not bool:
        raise ValueError("disclose_budget must be a boolean")
    _check_worker(gateway, tools)
    call = gateway.call(bounds, send)
    # A truncated reply can contain a partial tool block. Log it, never dispatch it.
    if call.reply.content.stop_reason != "tool_use":
        return WorkerTurn(call, (), False)
    requests = call.reply.content.tool_calls
    ids = {request.call_id for request in requests}
    if len(ids) != len(requests) or any(not key.strip() for key in ids):
        raise InvalidReply("tool request IDs must be nonempty and unique within a turn")

    results: list[ToolReply] = []
    for request in requests:
        result = tools.call(request.name, request.args, dispatch_scope=_dispatch_scope(gateway))
        note = _budget_note(gateway, remaining=True) if disclose_budget else None
        results.append(ToolReply(request.call_id, result, note))
        if tools.finished:
            break
    return WorkerTurn(call, tuple(results), tools.finished)


def _usage_record(gateway: RunGateway) -> RunUsage:
    usage = gateway.budget.usage(gateway.log.run_id)
    held = gateway.budget.held(gateway.log.run_id)
    return RunUsage(
        tool_calls=usage.tool_calls,
        turns=usage.turns,
        tokens=usage.tokens,
        cost_usd=usage.cost_usd,
        held_tokens=held.tokens,
        held_cost_usd=held.cost_usd,
        calls_without_usage=held.calls,
        unreturned_call_ms=held.unreturned_ms,
    )


def _finish(gateway: RunGateway, result: WorkerRun) -> WorkerRun:
    gateway.log.record_run(
        RunRecord(
            run_id=gateway.log.run_id,
            stop=result.stop,
            budget_disclosed=result.budget_disclosed,
            elapsed_ms=result.elapsed_ms,
            usage=_usage_record(gateway),
            limit_scope=result.limit_scope,
            limit_dimension=result.limit_dimension,
            limit_basis=result.limit_basis,
        )
    )
    return result


class _ReplyWatch:
    """Notes the reply's status when a call fails after its reply had arrived."""

    def __init__(self) -> None:
        self.reply_status: int | None = None

    def around(self, send: Callable[[str, Deadline], Reply]) -> Callable[[str, Deadline], Reply]:
        def watched(model: str, deadline: Deadline) -> Reply:
            try:
                return send(model, deadline)
            except Exception:
                self.reply_status = deadline.reply_status
                raise

        return watched


def _record_error(
    gateway: RunGateway, error: BaseException, *, disclose_budget: bool, reply_status: int | None
) -> None:
    """Keep the ledger charge, including a reservation held after a failed attempt."""
    gateway.log.record_error(describe_failure(gateway.log.run_id, error, reply_status=reply_status))
    gateway.log.record_run(
        RunRecord(
            run_id=gateway.log.run_id,
            stop="error",
            budget_disclosed=disclose_budget,
            elapsed_ms=gateway.timer.elapsed_ms(),
            usage=_usage_record(gateway),
        )
    )


def _outgrown(error: Exception, too_long: Callable[[Exception], bool] | None) -> LimitBasis | None:
    """How we know that a request no longer fits, or None for any other failure."""
    if isinstance(error, RequestTooLarge):
        return "estimated"
    if too_long is not None and too_long(error):
        return "provider"
    return None


def run_model_worker(
    task: Task,
    gateway: RunGateway,
    tools: ToolLayer,
    prepare: Callable[[WorkerContext], PreparedTurn],
    *,
    disclose_budget: bool = False,
    too_long: Callable[[Exception], bool] | None = None,
) -> WorkerRun:
    """Stop on submission, refusal, a reply without tools, or a budget limit.

    A conversation that outgrows the context window is a budget limit too. A first request
    that does not fit is a configuration error instead. `too_long` recognises a provider's
    documented rejection of an oversized request, for providers that have one.
    """
    if type(disclose_budget) is not bool:
        raise ValueError("disclose_budget must be a boolean")
    run_id = gateway.log.run_id
    budget = gateway.budget
    if _check_worker(gateway, tools) != Usage():
        raise ValueError(f"expected a fresh {tools.role} run")

    prompt = opening_prompt(
        task.prompt,
        budget.run_limits(run_id),
        wall_time_ms=gateway.timer.limit_ms,
        disclose_budget=disclose_budget,
    )
    history: list[Exchange] = []
    watch = _ReplyWatch()

    def limited(
        scope: LimitScope, dimension: LimitDimension, basis: LimitBasis | None = None
    ) -> WorkerRun:
        return _finish(
            gateway,
            WorkerRun(
                "budget",
                budget.usage(run_id),
                gateway.timer.elapsed_ms(),
                disclose_budget,
                scope,
                dimension,
                basis,
            ),
        )

    while True:
        try:
            gateway.timer.remaining_seconds()
            budget.check_worker_capacity(run_id)
            context = WorkerContext(prompt, tuple(tools.specs()), tuple(history))
            prepared = prepare(context)
            turn = run_worker_turn(
                gateway,
                tools,
                prepared.bounds,
                watch.around(prepared.send),
                disclose_budget=disclose_budget,
            )
        except BudgetExceeded as error:
            return limited(error.scope, error.dimension)
        except Exception as error:
            basis = _outgrown(error, too_long) if history else None
            if basis is not None:
                return limited("run", "context_window", basis)
            _record_error(
                gateway,
                error,
                disclose_budget=disclose_budget,
                reply_status=watch.reply_status,
            )
            raise
        content = turn.call.reply.content
        if content.refused:
            return _finish(
                gateway,
                WorkerRun(
                    "refused", budget.usage(run_id), gateway.timer.elapsed_ms(), disclose_budget
                ),
            )
        if content.context_full:
            return limited("run", "context_window", "provider")
        if turn.submitted or not turn.results:
            return _finish(
                gateway,
                WorkerRun(
                    "submitted" if turn.submitted else "no_report",
                    budget.usage(run_id),
                    gateway.timer.elapsed_ms(),
                    disclose_budget,
                ),
            )
        history.append(Exchange(content.text, content.tool_calls, turn.results))
