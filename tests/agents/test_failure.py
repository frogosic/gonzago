import json
from pathlib import Path

import httpx2
import pytest
from pydantic import ValidationError

from gonzago.agents.budget import UnpricedUsage
from gonzago.agents.failure import (
    RunStopped,
    describe_failure,
    error_records,
    failure_record,
    stopped_run,
)
from gonzago.events.schema import RunError
from gonzago.events.store import LogError

REQUEST_ID = "req_00000000000000000500"
UUID = "00000000-0000-4000-8000-000000000500"


class StatusError(Exception):
    def __init__(self, status: int = 500, request_id: object = REQUEST_ID) -> None:
        self.status_code = status
        self.request_id = request_id
        self.code = self.type = self.message = "LEAKME"
        self.body = {"message": "LEAKME", "type": "LEAKME", "code": "LEAKME"}
        super().__init__("LEAKME")


class HeaderError(Exception):
    def __init__(self, headers: dict[str, str]) -> None:
        self.headers = headers
        super().__init__("LEAKME")


def wrapped(cause: Exception) -> Exception:
    error = RuntimeError("LEAKME")
    error.__cause__ = cause
    return error


def test_a_record_keeps_only_the_status_category_and_request_id() -> None:
    assert describe_failure("run-1", StatusError()) == RunError(
        run_id="run-1",
        error="StatusError",
        category="provider_failure",
        status=500,
        request_id=REQUEST_ID,
    )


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
        (ValueError("LEAKME"), "invalid_reply"),
        (json.JSONDecodeError("LEAKME", "LEAKME", 0), "invalid_reply"),
        (LogError("LEAKME"), "harness"),
        (UnpricedUsage("LEAKME"), "harness"),
        (OSError("LEAKME"), "harness"),
    ],
)
def test_an_error_without_a_status_is_sorted_by_its_cause(error: Exception, category: str) -> None:
    record = describe_failure("run-1", error)

    assert (record.category, record.status) == (category, None)
    assert "LEAKME" not in record.model_dump_json()


@pytest.mark.parametrize("name", ["x-request-id", "request-id", "mistral-request-id"])
@pytest.mark.parametrize("value", [REQUEST_ID, UUID])
def test_a_request_id_in_a_known_format_is_kept(name: str, value: str) -> None:
    assert describe_failure("run-1", HeaderError({name: value})).request_id == value


@pytest.mark.parametrize(
    "value",
    [
        "LEAKME",
        "sk-" + "0" * 32,
        "0" * 32,  # the shape of a Mistral key
        f"{REQUEST_ID} LEAKME",
        f"{REQUEST_ID}\n",
        f"LEAKME-{UUID}",
        "req_" + "0" * 41,
        "req_LEAKME",
        500,
    ],
)
def test_any_other_request_id_is_dropped(value: object) -> None:
    assert describe_failure("run-1", StatusError(request_id=value)).request_id is None
    if isinstance(value, str):
        assert describe_failure("run-1", HeaderError({"x-request-id": value})).request_id is None
        with pytest.raises(ValidationError):
            RunError(run_id="run-1", error="E", category="harness", request_id=value)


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
