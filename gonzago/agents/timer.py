"""Wall-time budget for one sequential run, excluding local tool execution."""

from collections.abc import Generator
from contextlib import contextmanager

from gonzago.agents.budget import BudgetExceeded
from gonzago.sandbox.clock import Clock, SystemClock


class RunTimer:
    """Start immediately. Only the runner may pause the timer for a local tool."""

    def __init__(self, *, limit_ms: int, hard_cap_ms: int, clock: Clock | None = None) -> None:
        if any(type(value) is not int or value < 0 for value in (limit_ms, hard_cap_ms)):
            raise ValueError("time limits must be non-negative integer milliseconds")
        if limit_ms > hard_cap_ms:
            raise BudgetExceeded("run", "wall_time_ms")
        self._clock = clock if clock is not None else SystemClock()
        self._limit_ns = limit_ms * 1_000_000
        self._started_ns = self._now_ns()
        self._excluded_ns = 0
        self._paused_ns: int | None = None

    def _now_ns(self) -> int:
        return round(self._clock.monotonic() * 1_000_000_000)

    def _elapsed_ns(self, now_ns: int) -> int:
        end = now_ns if self._paused_ns is None else self._paused_ns
        return end - self._started_ns - self._excluded_ns

    @property
    def limit_ms(self) -> int:
        return self._limit_ns // 1_000_000

    def remaining_ms(self) -> int:
        """Whole milliseconds for display, never rounded up or negative."""
        return max(0, self._limit_ns - self._elapsed_ns(self._now_ns())) // 1_000_000

    def elapsed_ms(self) -> float:
        """Include overruns so the reported duration is never capped."""
        return self._elapsed_ns(self._now_ns()) / 1_000_000

    def _remaining_ns(self, now_ns: int) -> int:
        if self._paused_ns is not None:
            raise RuntimeError("local tool already running")
        remaining = self._limit_ns - self._elapsed_ns(now_ns)
        if remaining <= 0:
            raise BudgetExceeded("run", "wall_time_ms")
        return remaining

    def remaining_seconds(self) -> float:
        """Check before dispatch or after a reply; return the request timeout."""
        return self._remaining_ns(self._now_ns()) / 1_000_000_000

    @contextmanager
    def local_tool(self) -> Generator[None]:
        """Exclude just the local call, including when it raises."""
        start = self._now_ns()
        self._remaining_ns(start)
        self._paused_ns = start
        try:
            yield
        finally:
            self._excluded_ns += self._now_ns() - start
            self._paused_ns = None
