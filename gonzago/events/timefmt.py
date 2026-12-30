"""Public time format: UTC timestamps, millisecond durations, integer steps."""

import math
from datetime import UTC, datetime
from typing import Annotated

from pydantic import BeforeValidator, Field, PlainSerializer, ValidationInfo

_UTC_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"


def format_utc(seconds: float) -> str:
    """Format Unix seconds as ISO 8601 UTC with microseconds."""
    if not math.isfinite(seconds):
        raise ValueError("timestamp must be finite")
    try:
        return datetime.fromtimestamp(seconds, UTC).strftime(_UTC_FORMAT)
    except (OverflowError, OSError, ValueError) as error:
        raise ValueError("timestamp is out of range") from error


def parse_utc(value: str) -> float:
    """Parse an ISO 8601 UTC timestamp with microseconds back to Unix seconds."""
    if not value.endswith("Z") or "T" not in value:
        raise ValueError("timestamp must be ISO 8601 UTC with a trailing Z")
    try:
        parsed = datetime.strptime(value, _UTC_FORMAT).replace(tzinfo=UTC)
    except ValueError as error:
        raise ValueError("timestamp must use UTC microseconds") from error
    formatted = parsed.strftime(_UTC_FORMAT)
    if formatted != value:
        raise ValueError("timestamp must use UTC microseconds")
    return parsed.timestamp()


def canonical_utc(seconds: float) -> float:
    """Keep the microsecond value that the saved timestamp can round-trip."""
    return parse_utc(format_utc(seconds))


def _parse_started_at(value: object, info: ValidationInfo) -> float:
    if isinstance(value, str):
        return parse_utc(value)
    if info.mode == "python" and isinstance(value, int | float) and not isinstance(value, bool):
        return canonical_utc(float(value))
    raise ValueError("timestamp must be an ISO 8601 UTC string")


UtcTimestamp = Annotated[
    float,
    BeforeValidator(_parse_started_at),
    PlainSerializer(format_utc, return_type=str, when_used="json"),
]
Milliseconds = Annotated[float, Field(ge=0)]
