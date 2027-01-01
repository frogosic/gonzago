import pytest

from gonzago.events.schema import Event
from gonzago.events.timefmt import canonical_utc, format_utc, parse_utc
from tests.events.test_schema import event_data


def test_utc_timestamps_round_trip_through_microseconds() -> None:
    seconds = 1_796_083_200.003
    text = format_utc(seconds)

    assert text == "2026-12-01T00:00:00.003000Z"
    assert parse_utc(text) == seconds
    assert canonical_utc(seconds) == seconds


@pytest.mark.parametrize(
    "value",
    ["2026-12-01T00:00:00Z", "2026-12-01 00:00:00.003000Z", "2026-12-01T00:00:00.003000+00:00"],
)
def test_utc_timestamps_must_use_the_saved_format(value: str) -> None:
    with pytest.raises(ValueError, match="timestamp must"):
        parse_utc(value)


def test_python_records_keep_numeric_clock_values() -> None:
    event = Event.model_validate(event_data(started_at=1_765_983_600.25))

    assert event.started_at == 1_765_983_600.25
