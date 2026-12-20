"""One model turn and its ordered local tool results for a worker."""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass

from gonzago.agents.gateway import ModelCall, Reply, RunGateway
from gonzago.agents.pricing import CallBounds
from gonzago.sandbox.tools import Result, ToolLayer


@dataclass(frozen=True)
class ToolReply:
    call_id: str
    result: Result


@dataclass(frozen=True)
class WorkerTurn:
    call: ModelCall
    results: tuple[ToolReply, ...]
    submitted: bool


@contextmanager
def _dispatch_scope(gateway: RunGateway) -> Generator[None]:
    with gateway.timer.local_tool():
        gateway.budget.count_tool_call(gateway.log.run_id)
        yield


def run_worker_turn(
    gateway: RunGateway,
    tools: ToolLayer,
    bounds: CallBounds,
    send: Callable[[str, float], Reply],
) -> WorkerTurn:
    """Dispatch only a logged, on-time reply. Budget failures stop the batch."""
    if gateway.role != "worker" or tools.role != "worker" or tools.finished:
        raise ValueError("expected an unfinished worker run")
    if tools.log is not gateway.log:
        raise ValueError("gateway and tools must share one log writer")
    usage = gateway.budget.usage(gateway.log.run_id)
    if (usage.turns, usage.tool_calls) != (tools.log.next_turn, tools.log.next_step):
        raise ValueError("worker budget and log counters differ")

    call = gateway.call(bounds, send)
    requests = call.reply.content.tool_calls
    ids = {request.call_id for request in requests}
    if len(ids) != len(requests) or any(not key.strip() for key in ids):
        raise ValueError("tool request IDs must be nonempty and unique within a turn")

    results: list[ToolReply] = []
    for request in requests:
        result = tools.call(request.name, request.args, dispatch_scope=_dispatch_scope(gateway))
        results.append(ToolReply(request.call_id, result))
        if tools.finished:
            break
    return WorkerTurn(call, tuple(results), tools.finished)
