from gonzago.sandbox.clock import FakeClock, SystemClock


def test_a_fake_clock_advances_by_one_tick_per_reading() -> None:
    clock = FakeClock(start=1000.0, tick_ms=5)

    assert clock.wall() == 1000.0
    assert clock.monotonic() == 0.005
    assert clock.monotonic() == 0.010
    assert clock.wall() == 1000.015


def test_fake_clocks_with_the_same_settings_agree() -> None:
    first, second = FakeClock(), FakeClock()

    assert [first.monotonic() for _ in range(5)] == [second.monotonic() for _ in range(5)]


def test_the_system_clock_moves_forward() -> None:
    clock = SystemClock()
    start = clock.monotonic()

    assert clock.monotonic() >= start
    assert clock.wall() > 1_700_000_000
