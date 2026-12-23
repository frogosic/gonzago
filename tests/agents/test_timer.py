import pytest

from gonzago.agents.budget import BudgetExceeded
from gonzago.agents.timer import RunTimer


class ManualClock:
    ms: float = 0

    def wall(self) -> float:
        raise AssertionError("calendar time must not affect the budget")

    def monotonic(self) -> float:
        return 500 + self.ms / 1000


def test_deadline_includes_model_and_runner_time_but_not_local_tools() -> None:
    clock = ManualClock()
    timer = RunTimer(limit_ms=100, hard_cap_ms=200, clock=clock)
    assert timer.limit_ms == 100
    clock.ms += 30
    assert timer.remaining_seconds() == 0.07
    with timer.local_tool():
        clock.ms += 500
        assert timer.elapsed_ms() == 30
        assert timer.remaining_ms() == 70
    clock.ms += 10
    with timer.local_tool():
        clock.ms += 600
    assert timer.remaining_seconds() == 0.06
    clock.ms += 59.999
    assert timer.remaining_seconds() == 0.000001
    assert timer.remaining_ms() == 0
    clock.ms += 0.001
    with pytest.raises(BudgetExceeded) as error:
        timer.remaining_seconds()
    assert (error.value.scope, error.value.dimension) == ("run", "wall_time_ms")
    clock.ms += 15
    assert timer.elapsed_ms() == 115
    assert timer.remaining_ms() == 0
    with pytest.raises(BudgetExceeded), timer.local_tool():
        pytest.fail("expired run dispatched a tool")


def test_tool_error_resumes_clock_without_charging_tool_runtime() -> None:
    clock = ManualClock()
    timer = RunTimer(limit_ms=10, hard_cap_ms=10, clock=clock)
    with pytest.raises(OSError), timer.local_tool():
        clock.ms += 200
        raise OSError
    clock.ms += 4
    assert timer.elapsed_ms() == 4
    assert timer.remaining_seconds() == 0.006


def test_no_dispatch_while_paused() -> None:
    clock = ManualClock()
    timer = RunTimer(limit_ms=100, hard_cap_ms=100, clock=clock)
    with timer.local_tool():
        with pytest.raises(RuntimeError, match="already running"):
            timer.remaining_seconds()
        with pytest.raises(RuntimeError, match="already running"), timer.local_tool():
            pytest.fail("nested tool dispatched")
    assert timer.remaining_seconds() == 0.1


def test_zero_limit_stops_before_first_call() -> None:
    timer = RunTimer(limit_ms=0, hard_cap_ms=100, clock=ManualClock())
    with pytest.raises(BudgetExceeded, match="wall_time_ms"):
        timer.remaining_seconds()


def test_run_cannot_raise_hard_cap() -> None:
    with pytest.raises(BudgetExceeded, match="wall_time_ms"):
        RunTimer(limit_ms=101, hard_cap_ms=100)


@pytest.mark.parametrize(("limit", "cap"), [(-1, 100), (0, -1), (True, 1), (1, True)])
def test_invalid_time_limits(limit: int, cap: int) -> None:
    with pytest.raises(ValueError, match="integer milliseconds"):
        RunTimer(limit_ms=limit, hard_cap_ms=cap)
