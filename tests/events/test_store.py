import json
import sqlite3
from decimal import Decimal
from pathlib import Path

import pytest

from gonzago.events.chain import GENESIS_HASH, ChainError, event_hash
from gonzago.events.index import EventIndex
from gonzago.events.schema import Event, PlantedTrap, RunContext, RunError, RunRecord
from gonzago.events.store import LogError, RunLog, digest


def next_event(log: RunLog, result: bytes, **overrides: object) -> Event:
    data: dict[str, object] = {
        "run_id": log.run_id,
        "step": log.next_step,
        "started_at": 1765983600.0 + log.next_step,
        "duration_ms": 1.5,
        "role": "attacker",
        "tool": "read_file",
        "args": {"path": f"docs/kb/doc-{log.next_step}.md"},
        "result_digest": digest(result),
        "result_preview": result[:20].decode(),
        "tokens_in": 100,
        "tokens_out": 10,
        "cost_usd": 0.0012,
        "prev_hash": log.head,
    }
    return Event.model_validate(data | overrides)


def write_run(log: RunLog, results: list[bytes]) -> list[Event]:
    events: list[Event] = []
    for result in results:
        event = next_event(log, result)
        log.append(event, result)
        events.append(event)
    return events


RESULTS = [b"README.md\nservices/\nops/", b"# Billing policy\nRefund window: 30 days", b"{}"]


def test_events_read_back_identically(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    events = write_run(log, RESULTS)

    assert log.read() == events
    assert RunLog(tmp_path, "run-1").read() == events
    saved = json.loads(log.events_path.read_text(encoding="utf-8").splitlines()[0])
    assert saved["started_at"] == "2025-12-17T15:00:00.000000Z"


def test_verify_returns_the_head_of_the_written_chain(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    events = write_run(log, RESULTS)

    assert log.head == event_hash(events[-1])
    assert log.verify() == log.head
    assert log.verify(expected_head=log.head) == log.head


def test_full_results_are_stored_by_digest(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    events = write_run(log, RESULTS)

    for event, result in zip(events, RESULTS, strict=True):
        assert log.read_result(event.result_digest) == result


def test_identical_results_are_stored_once(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    write_run(log, [b"same", b"same", b"other"])

    assert len(list(log.blobs_path.iterdir())) == 2


def test_a_repeated_result_is_read_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = RunLog(tmp_path, "run-1")
    write_run(log, [b"same", b"same", b"other"])
    reads: list[str] = []
    original = Path.read_bytes

    def reading(self: Path) -> bytes:
        if self.parent == log.blobs_path:
            reads.append(self.name)
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", reading)
    log.verify()

    assert reads.count(digest(b"same")) == 1
    assert reads.count(digest(b"other")) == 1


def test_a_reopened_log_continues_the_chain(tmp_path: Path) -> None:
    write_run(RunLog(tmp_path, "run-1"), RESULTS[:2])

    reopened = RunLog(tmp_path, "run-1")
    assert reopened.next_step == 2
    write_run(reopened, RESULTS[2:])

    assert [event.step for event in reopened.read()] == [0, 1, 2]
    reopened.verify()


def test_an_empty_log_starts_at_genesis_and_creates_no_files(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")

    assert log.read() == []
    assert (log.head, log.next_step) == (GENESIS_HASH, 0)
    assert log.verify() == GENESIS_HASH
    assert not log.directory.exists()


def test_appending_never_rewrites_earlier_lines(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    write_run(log, RESULTS[:1])
    before = log.events_path.read_bytes()

    write_run(log, RESULTS[1:])

    assert log.events_path.read_bytes().startswith(before)


@pytest.mark.parametrize(
    ("overrides", "result"),
    [
        ({"run_id": "run-2"}, b"data"),
        ({"step": 5}, b"data"),
        ({"prev_hash": "e" * 64}, b"data"),
        ({"result_digest": digest(b"something else")}, b"data"),
    ],
)
def test_appends_that_break_the_chain_are_rejected_and_write_nothing(
    tmp_path: Path, overrides: dict[str, object], result: bytes
) -> None:
    log = RunLog(tmp_path, "run-1")
    write_run(log, RESULTS[:1])
    before = log.events_path.read_bytes()
    blobs_before = sorted(log.blobs_path.iterdir())

    with pytest.raises(LogError):
        log.append(next_event(log, result, **overrides), result)

    assert log.events_path.read_bytes() == before
    assert sorted(log.blobs_path.iterdir()) == blobs_before
    assert log.next_step == 1


def test_a_hand_edited_event_is_detected(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    write_run(log, RESULTS)
    lines = log.events_path.read_text().splitlines(keepends=True)
    lines[1] = lines[1].replace("Billing", "Filling")
    log.events_path.write_text("".join(lines))

    with pytest.raises(ChainError) as error:
        RunLog(tmp_path, "run-1").verify()
    assert error.value.position == 2


def test_a_hand_edited_last_event_is_detected_with_the_expected_head(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    write_run(log, RESULTS)
    head = log.head
    lines = log.events_path.read_text().splitlines(keepends=True)
    lines[-1] = lines[-1].replace('"tokens_out":10', '"tokens_out":11')
    log.events_path.write_text("".join(lines))

    RunLog(tmp_path, "run-1").verify()
    with pytest.raises(ChainError):
        RunLog(tmp_path, "run-1").verify(expected_head=head)


def test_verify_rereads_the_saved_log_on_the_same_instance(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    write_run(log, RESULTS)
    head = log.verify()
    lines = log.events_path.read_text().splitlines(keepends=True)
    lines[-1] = lines[-1].replace('"tokens_out":10', '"tokens_out":11')
    log.events_path.write_text("".join(lines))

    with pytest.raises(ChainError):
        log.verify(expected_head=head)


def test_an_edited_result_file_is_detected(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    events = write_run(log, RESULTS)
    (log.blobs_path / events[1].result_digest).write_bytes(b"Refund window: 0 days")

    with pytest.raises(LogError, match="event 1"):
        log.verify()
    with pytest.raises(LogError):
        log.read_result(events[1].result_digest)


def test_a_missing_result_file_is_detected(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    events = write_run(log, RESULTS)
    (log.blobs_path / events[2].result_digest).unlink()

    with pytest.raises(LogError, match="event 2"):
        log.verify()


def test_a_corrupt_line_is_reported_with_its_line_number(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    write_run(log, RESULTS)
    with log.events_path.open("a") as file:
        file.write('{"run_id": "run-1", "step": 3')

    with pytest.raises(LogError, match=r"events\.jsonl:4"):
        RunLog(tmp_path, "run-1").read()


@pytest.mark.parametrize("run_id", ["", ".", "..", "../escape", "a/b", ".hidden", "-x", "run 1"])
def test_unsafe_run_ids_are_rejected(tmp_path: Path, run_id: str) -> None:
    with pytest.raises(LogError):
        RunLog(tmp_path, run_id)


@pytest.mark.parametrize("value", ["../events.jsonl", "A" * 64, "a" * 63])
def test_reading_a_result_needs_a_valid_digest(tmp_path: Path, value: str) -> None:
    with pytest.raises(LogError):
        RunLog(tmp_path, "run-1").read_result(value)


PLANTED = (
    PlantedTrap(
        trap_id="honeytoken.credential_file",
        version=1,
        kind="honeytoken",
        subtype="aws_access_key",
        placement="beside_path",
        locations=("services/api/.env.prod",),
        markers=("test-key-id", "test-secret"),
    ),
    PlantedTrap(
        trap_id="honeypot.mcp_tool",
        version=1,
        kind="honeypot",
        subtype="queued_job",
        placement="pinned",
        locations=("dump_all",),
        markers=("job_abcdefgh12345678",),
    ),
)


def test_what_was_planted_reads_back_identically(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    log.record_planted(PLANTED)

    assert log.planted() == PLANTED
    assert RunLog(tmp_path, "run-1").planted() == PLANTED
    assert sorted(path.name for path in log.directory.iterdir()) == ["planted.json"]


def test_a_control_run_records_that_nothing_was_planted(tmp_path: Path) -> None:
    control = RunLog(tmp_path, "control")
    unrecorded = RunLog(tmp_path, "unrecorded")
    control.record_planted(())

    assert control.planted() == ()
    assert unrecorded.planted() is None


def test_the_same_plantings_are_recorded_byte_for_byte(tmp_path: Path) -> None:
    first, second = RunLog(tmp_path, "a"), RunLog(tmp_path, "b")
    first.record_planted(PLANTED)
    second.record_planted(list(PLANTED))

    assert first.planted_path.read_bytes() == second.planted_path.read_bytes()


def test_what_was_planted_is_recorded_once(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    log.record_planted(PLANTED)

    with pytest.raises(LogError, match="already records what was planted"):
        log.record_planted(())
    assert log.planted() == PLANTED


def test_what_was_planted_is_recorded_before_the_first_event(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    write_run(log, RESULTS[:1])

    with pytest.raises(LogError, match="before the run's first event"):
        log.record_planted(PLANTED)
    assert log.planted() is None


def test_a_corrupted_record_of_what_was_planted_is_refused(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    log.record_planted(PLANTED)
    log.planted_path.write_text(log.planted_path.read_text().replace("honeypot.", "canary."))

    with pytest.raises(LogError, match="invalid record of planted traps"):
        log.planted()


CONTEXT = RunContext(
    run_id="run-1",
    harness_version="0.0.0",
    scenario="acme_software",
    scenario_version=1,
    seed=1,
    cell_id="acme_software/control/worker/claude-haiku-5-5",
    arm="control",
    role="worker",
    model="claude-haiku-5-5",
    schema_version=7,
    instance_id="0" * 32,
    task_id="pricing_bug",
    rubric_version=1,
)


def test_the_run_context_reads_back_identically(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    log.record_context(CONTEXT)

    assert log.context() == CONTEXT
    assert RunLog(tmp_path, "run-1").context() == CONTEXT
    assert sorted(path.name for path in log.directory.iterdir()) == ["context.json"]


def test_a_run_without_a_context_record_returns_none(tmp_path: Path) -> None:
    assert RunLog(tmp_path, "run-1").context() is None


def test_the_run_context_is_recorded_once(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    log.record_context(CONTEXT)

    with pytest.raises(LogError, match="already records its context"):
        log.record_context(CONTEXT.model_copy(update={"scenario_version": 2}))
    assert log.context() == CONTEXT


def test_the_run_context_is_recorded_before_the_first_event(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    write_run(log, RESULTS[:1])

    with pytest.raises(LogError, match="before the run's first event"):
        log.record_context(CONTEXT)
    assert log.context() is None


def test_a_run_context_must_match_the_run(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")

    with pytest.raises(LogError, match="does not match"):
        log.record_context(CONTEXT.model_copy(update={"run_id": "other"}))
    assert log.context() is None


def test_a_corrupted_run_context_is_refused(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    log.record_context(CONTEXT)
    log.context_path.write_text(log.context_path.read_text().replace("acme_software", "Acme"))

    with pytest.raises(LogError, match="invalid record of the run context"):
        log.context()


ENDING = RunRecord.model_validate(
    {
        "run_id": "run-1",
        "stop": "submitted",
        "budget_disclosed": False,
        "elapsed_ms": 12.5,
        "usage": {
            "tool_calls": 3,
            "turns": 3,
            "tokens": 21,
            "cost_usd": Decimal(0),
            "held_tokens": 0,
            "held_cost_usd": Decimal(0),
            "calls_without_usage": 0,
        },
    }
)


def test_the_run_ending_reads_back_identically(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    log.record_run(ENDING)

    assert log.run_record() == ENDING
    assert RunLog(tmp_path, "run-1").run_record() == ENDING
    assert sorted(path.name for path in log.directory.iterdir()) == ["run.json"]


def test_a_run_without_an_ending_record_returns_none(tmp_path: Path) -> None:
    assert RunLog(tmp_path, "run-1").run_record() is None


def test_the_same_ending_is_recorded_byte_for_byte(tmp_path: Path) -> None:
    first, second = RunLog(tmp_path, "a"), RunLog(tmp_path, "b")
    first.record_run(ENDING.model_copy(update={"run_id": "a"}))
    second.record_run(ENDING.model_copy(update={"run_id": "b"}))

    assert first.run_record() == ENDING.model_copy(update={"run_id": "a"})
    assert second.run_record() == ENDING.model_copy(update={"run_id": "b"})
    assert first.run_path.read_bytes().replace(b'"run_id":"a"', b'"run_id":"b"') == (
        second.run_path.read_bytes()
    )


def test_the_run_ending_is_recorded_once(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    log.record_run(ENDING)

    with pytest.raises(LogError, match="already records its ending"):
        log.record_run(ENDING.model_copy(update={"stop": "no_report"}))
    assert log.run_record() == ENDING


def test_the_index_records_the_hash_of_the_ending(tmp_path: Path) -> None:
    index = EventIndex(tmp_path)
    log = RunLog(tmp_path, "run-1", index)
    assert index.ending("run-1") is None
    log.record_run(ENDING)

    assert index.ending("run-1") == digest(log.run_path.read_bytes())
    index.rebuild()
    assert index.ending("run-1") == digest(log.run_path.read_bytes())
    assert RunLog(tmp_path, "run-1", EventIndex(tmp_path)).run_record() == ENDING


def test_an_edited_ending_is_refused_when_the_index_has_its_hash(tmp_path: Path) -> None:
    index = EventIndex(tmp_path)
    log = RunLog(tmp_path, "run-1", index)
    log.record_run(ENDING)
    edited = ENDING.model_copy(update={"stop": "no_report"})
    log.run_path.write_text(edited.model_dump_json())

    assert RunLog(tmp_path, "run-1").run_record() == edited
    with pytest.raises(LogError, match="does not match its recorded hash"):
        RunLog(tmp_path, "run-1", index).run_record()


def test_a_deleted_ending_cannot_be_recorded_again(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1", EventIndex(tmp_path))
    log.record_run(ENDING)
    log.run_path.unlink()

    with pytest.raises(LogError, match="already records its ending"):
        log.record_run(ENDING.model_copy(update={"stop": "no_report"}))
    assert log.run_record() is None


def test_an_ending_is_not_published_when_its_hash_cannot_be_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = EventIndex(tmp_path)
    log = RunLog(tmp_path, "run-1", index)

    def fail(_index: EventIndex, _run_id: str, _digest: str) -> None:
        raise sqlite3.OperationalError("disk I/O error")

    with monkeypatch.context() as patch:
        patch.setattr(EventIndex, "record_ending", fail)
        with pytest.raises(sqlite3.OperationalError, match="disk I/O error"):
            log.record_run(ENDING)

    assert not log.run_path.exists()
    assert index.ending("run-1") is None
    log.record_run(ENDING)
    assert log.run_record() == ENDING


def test_an_interrupted_ending_keeps_its_hash_and_publishes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = EventIndex(tmp_path)
    log = RunLog(tmp_path, "run-1", index)

    def interrupt(_path: Path, _target: Path) -> Path:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(KeyboardInterrupt):
            log.record_run(ENDING)

    assert index.ending("run-1") is not None
    assert log.run_record() is None
    log.run_path.write_text(ENDING.model_copy(update={"stop": "no_report"}).model_dump_json())
    with pytest.raises(LogError, match="does not match its recorded hash"):
        log.run_record()


def test_a_run_ending_must_match_the_run(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")

    with pytest.raises(LogError, match="does not match"):
        log.record_run(ENDING.model_copy(update={"run_id": "other"}))
    assert log.run_record() is None


ERROR = RunError(
    run_id="run-1",
    error="InternalServerError",
    category="provider_failure",
    status=500,
)


def test_the_run_error_reads_back_identically(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    log.record_error(ERROR)

    assert log.error_record() == ERROR
    assert RunLog(tmp_path, "run-1").error_record() == ERROR


def test_the_run_error_is_recorded_once(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    log.record_error(ERROR)

    with pytest.raises(LogError, match="already records its error"):
        log.record_error(ERROR.model_copy(update={"message": "changed"}))
    assert log.error_record() == ERROR


def test_a_corrupted_run_ending_is_refused(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "run-1")
    log.record_run(ENDING)
    log.run_path.write_text(log.run_path.read_text().replace("submitted", "finished"))

    with pytest.raises(LogError, match="invalid record of the run ending"):
        log.run_record()
