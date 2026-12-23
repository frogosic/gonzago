from pathlib import Path

import httpx2
import pytest
from anthropic import Anthropic, InternalServerError

from gonzago.agents.failure import (
    RunStopped,
    describe_failure,
    error_records,
    failure_record,
    stopped_run,
)
from gonzago.events.schema import RunError


class StatusError(Exception):
    def __init__(self) -> None:
        self.status_code = 500
        self.request_id = "req_test_500"
        self.code = "internal"
        self.type = "server_error"
        self.message = "Error code: 500 - The server had an error"
        self.body = {
            "message": "The server had an error",
            "type": "server_error",
            "code": "internal",
            "secret": "LEAKME",
        }
        super().__init__(self.message)


class BodyDumpError(Exception):
    def __init__(self) -> None:
        self.status_code = 500
        self.headers = {"x-request-id": "mistral-req-1"}
        self.body = '{"message":"upstream failed","type":"server_error","secret":"LEAKME"}'
        self.message = 'API error Status 500. Body: {"secret":"LEAKME"}'
        super().__init__(self.message)


def test_describe_failure_keeps_status_request_id_and_short_message() -> None:
    record = describe_failure("run-1", StatusError())

    assert record == RunError(
        run_id="run-1",
        error="StatusError",
        status=500,
        request_id="req_test_500",
        code="internal",
        type="server_error",
        message="The server had an error",
    )
    assert "LEAKME" not in record.model_dump_json()


def test_describe_failure_reads_a_json_body_and_drops_a_raw_dump() -> None:
    record = describe_failure("run-1", BodyDumpError())

    assert record.status == 500
    assert record.request_id == "mistral-req-1"
    assert record.type == "server_error"
    assert record.message == "upstream failed"
    dumped = record.model_dump_json()
    assert "LEAKME" not in dumped
    assert "Body:" not in dumped


def test_describe_failure_keeps_a_plain_timeout_message() -> None:
    record = describe_failure("run-1", TimeoutError("no reply"))

    assert record.error == "TimeoutError"
    assert record.status is None
    assert record.request_id is None
    assert record.message == "no reply"


def test_describe_failure_omits_an_anthropic_message_that_embeds_the_body() -> None:
    payload = {
        "type": "error",
        "error": {"type": "api_error", "secret": "LEAKME"},
        "unrelated": "SHOULD_NOT_SURVIVE",
    }

    def handle(request: httpx2.Request) -> httpx2.Response:
        del request
        return httpx2.Response(500, headers={"request-id": "req_anth_1"}, json=payload)

    with httpx2.Client(transport=httpx2.MockTransport(handle), trust_env=False) as http:
        client = Anthropic(
            api_key="invalid-test-placeholder",
            http_client=http,
            max_retries=0,
        )
        with pytest.raises(InternalServerError) as caught:
            client.messages.create(
                model="claude-haiku-5-5",
                max_tokens=16,
                messages=[{"role": "user", "content": "hi"}],
            )

    record = describe_failure("run-1", caught.value)
    dumped = record.model_dump_json()
    assert record.status == 500
    assert record.request_id == "req_anth_1"
    assert record.type == "api_error"
    assert record.message is None
    assert "LEAKME" not in dumped
    assert "SHOULD_NOT_SURVIVE" not in dumped
    assert "LEAKME" in str(caught.value)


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
