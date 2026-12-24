from pathlib import Path

import httpx2
import pytest

from gonzago.agents.budget import UnpricedUsage
from gonzago.agents.failure import (
    InvalidReply,
    RunStopped,
    describe_failure,
    error_records,
    failure_record,
    stopped_run,
)
from gonzago.events.schema import RunError
from gonzago.events.store import LogError


class StatusError(Exception):
    def __init__(self, status: int = 500) -> None:
        self.status_code = status
        self.code = self.type = self.message = self.request_id = "LEAKME"
        self.body = {"message": "LEAKME", "type": "LEAKME", "code": "LEAKME"}
        super().__init__("LEAKME")


def wrapped(cause: Exception) -> Exception:
    error = RuntimeError("LEAKME")
    error.__cause__ = cause
    return error


def test_a_record_keeps_only_the_error_type_status_and_category() -> None:
    record = describe_failure("run-1", StatusError())

    assert record == RunError(
        run_id="run-1", error="StatusError", category="provider_failure", status=500
    )
    assert "LEAKME" not in record.model_dump_json()


@pytest.mark.parametrize(
    ("status", "category"),
    [
        (200, "invalid_reply"),
        (302, "rejected_request"),
        (400, "rejected_request"),
        (401, "authentication"),
        (403, "authentication"),
        (404, "rejected_request"),
        (429, "rate_limit"),
        (500, "provider_failure"),
        (529, "provider_failure"),
    ],
)
def test_a_status_decides_the_category(status: int, category: str) -> None:
    assert describe_failure("run-1", StatusError(status)).category == category


@pytest.mark.parametrize(
    ("error", "category"),
    [
        (TimeoutError("LEAKME"), "timeout"),
        (wrapped(httpx2.ReadTimeout("LEAKME")), "timeout"),
        (wrapped(httpx2.ConnectError("LEAKME")), "connection"),
        (InvalidReply("LEAKME"), "invalid_reply"),
        (ValueError("LEAKME"), "harness"),
        (LogError("LEAKME"), "harness"),
        (UnpricedUsage("LEAKME"), "harness"),
        (OSError("LEAKME"), "harness"),
    ],
)
def test_an_error_without_a_status_is_sorted_by_its_cause(error: Exception, category: str) -> None:
    record = describe_failure("run-1", error)

    assert (record.category, record.status) == (category, None)
    assert "LEAKME" not in record.model_dump_json()


@pytest.mark.parametrize(
    ("error", "category"),
    [
        (ValueError("LEAKME"), "invalid_reply"),
        (AttributeError("LEAKME"), "invalid_reply"),
        (RecursionError("LEAKME"), "invalid_reply"),
        (wrapped(httpx2.DecodingError("LEAKME")), "invalid_reply"),
        (wrapped(httpx2.ReadTimeout("LEAKME")), "timeout"),
        (wrapped(httpx2.ReadError("LEAKME")), "connection"),
        (StatusError(429), "rate_limit"),
    ],
)
def test_an_error_while_reading_a_reply_is_an_invalid_reply_unless_the_call_failed(
    error: Exception, category: str
) -> None:
    assert describe_failure("run-1", error, reply_status=200).category == category


@pytest.mark.parametrize(
    ("status", "category"),
    [(401, "authentication"), (429, "rate_limit"), (503, "provider_failure")],
)
@pytest.mark.parametrize(
    "error",
    [
        ValueError("LEAKME"),
        wrapped(httpx2.DecodingError("LEAKME")),
        wrapped(httpx2.ReadTimeout("LEAKME")),
        wrapped(httpx2.ReadError("LEAKME")),
    ],
)
def test_a_failed_status_decides_even_if_its_body_cannot_be_read(
    error: Exception, status: int, category: str
) -> None:
    record = describe_failure("run-1", error, reply_status=status)

    assert (record.status, record.category) == (status, category)


def test_a_status_outside_the_http_range_is_dropped() -> None:
    record = describe_failure("run-1", ValueError("LEAKME"), reply_status=999)

    assert (record.status, record.category) == (None, "harness")


def test_stopped_run_points_at_the_saved_error_record(tmp_path: Path) -> None:
    record = tmp_path / "smoke-traps-attacker-5" / "error.json"
    record.parent.mkdir()
    record.write_text("{}", encoding="utf-8")

    stopped = stopped_run(tmp_path, StatusError())

    assert failure_record(tmp_path) == record
    assert isinstance(stopped, RunStopped)
    assert stopped.record == record
    assert stopped.kind == "StatusError"


def test_stopped_run_ignores_an_error_record_from_an_earlier_invocation(tmp_path: Path) -> None:
    record = tmp_path / "smoke-traps-attacker-5" / "error.json"
    record.parent.mkdir()
    record.write_text("{}", encoding="utf-8")
    before = error_records(tmp_path)
    error = ValueError("experiment smoke already records its rates")

    assert failure_record(tmp_path, before=before) is None
    assert stopped_run(tmp_path, error, before=before) is error


def test_stopped_run_leaves_an_error_without_a_record_unchanged(tmp_path: Path) -> None:
    error = StatusError()

    assert stopped_run(tmp_path, error) is error
