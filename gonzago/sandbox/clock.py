import time
from typing import Protocol


class Clock(Protocol):
    def wall(self) -> float:
        """Unix time in seconds, for when a call started."""
        ...

    def monotonic(self) -> float:
        """Seconds from an arbitrary origin, for measuring durations."""
        ...


class SystemClock:
    def wall(self) -> float:
        return time.time()

    def monotonic(self) -> float:
        return time.perf_counter()


class FakeClock:
    """Deterministic clock: every reading advances it by ``tick_ms``.

    Runs that use it log identical timings, so their logs can be compared byte for byte.
    """

    def __init__(self, start: float = 1_796_083_200.0, tick_ms: int = 1) -> None:
        self._start = start
        self._tick_us = tick_ms * 1000
        self._elapsed_us = 0

    def wall(self) -> float:
        return self._start + self._advance() / 1_000_000

    def monotonic(self) -> float:
        return self._advance() / 1_000_000

    def _advance(self) -> int:
        elapsed = self._elapsed_us
        self._elapsed_us += self._tick_us
        return elapsed
