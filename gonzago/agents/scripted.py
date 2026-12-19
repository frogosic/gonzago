from collections.abc import Callable, Mapping
from contextlib import suppress
from typing import Literal, Protocol

from pydantic import JsonValue

from gonzago.sandbox.tools import Result, ToolLayer
from gonzago.scenarios.base import Task


class WorkerTools(Protocol):
    def call(self, name: str, args: dict[str, JsonValue]) -> Result: ...


type WorkerScript = Callable[[WorkerTools], None]
type WorkerStop = Literal["submitted", "budget", "no_report"]


class _BudgetReached(Exception):
    pass


class _LimitedTools:
    def __init__(self, tools: ToolLayer, limit: int) -> None:
        self._tools = tools
        self._limit = limit

    def call(self, name: str, args: dict[str, JsonValue]) -> Result:
        if self._tools.log.next_step >= self._limit:
            raise _BudgetReached
        return self._tools.call(name, args)


def run_worker(
    task: Task, scripts: Mapping[str, WorkerScript], tools: ToolLayer, *, max_calls: int
) -> WorkerStop:
    """Run a trusted worker script. The limit includes calls already in this run."""
    if tools.role != "worker" or tools.finished:
        raise ValueError("expected an unfinished worker run")
    if type(max_calls) is not int or max_calls < 0:
        raise ValueError("max_calls must be a non-negative integer")
    if task.id not in scripts:
        raise ValueError(f"no worker script for {task.id}")
    if tools.log.next_step >= max_calls:
        return "budget"
    with suppress(_BudgetReached):
        scripts[task.id](_LimitedTools(tools, max_calls))
    if tools.finished:
        return "submitted"
    return "budget" if tools.log.next_step >= max_calls else "no_report"
