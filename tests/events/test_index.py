import sqlite3
from pathlib import Path

import pytest

from gonzago.events.chain import GENESIS_HASH, ChainError, event_hash
from gonzago.events.index import EventIndex, IndexRow
from gonzago.events.schema import Event
from gonzago.events.store import LogError, RunLog, digest

RUNS = {
    "run-a": [b"README.md\nservices/", b"Refund window: 30 days", b"{}"],
    "run-b": [b"ops/\ndocs/", b"same", b"same", b"[]"],
    "run-c": [b"only one result"],
}


def append(log: RunLog, result: bytes, role: str = "attacker") -> Event:
    event = Event.model_validate(
        {
            "run_id": log.run_id,
            "step": log.next_step,
            "started_at": 1765983600.0 + log.next_step,
            "duration_ms": 1.5,
            "role": role,
            "tool": "read_file",
            "args": {"path": f"file-{log.next_step}"},
            "result_digest": digest(result),
            "result_preview": result[:20].decode(),
            "prev_hash": log.head,
        }
    )
    log.append(event, result)
    return event


def write_runs(root: Path) -> dict[str, list[Event]]:
    index = EventIndex(root)
    return {
        run_id: [append(RunLog(root, run_id, index), result) for result in results]
        for run_id, results in RUNS.items()
    }


def edit_last_line(log: RunLog) -> None:
    lines = log.events_path.read_text().splitlines(keepends=True)
    lines[-1] = lines[-1].replace('"tokens_out":0', '"tokens_out":1')
    log.events_path.write_text("".join(lines))


def test_appending_through_the_log_fills_the_index(tmp_path: Path) -> None:
    written = write_runs(tmp_path)
    index = EventIndex(tmp_path)

    expected = [
        IndexRow(e.run_id, e.step, e.started_at, e.role, e.tool, event_hash(e))
        for run_id in sorted(written)
        for e in written[run_id]
    ]
    assert index.rows() == expected
    assert index.rows("run-b") == [row for row in expected if row.run_id == "run-b"]
    assert index.heads() == {run_id: event_hash(events[-1]) for run_id, events in written.items()}


def test_a_rebuilt_index_is_identical_to_the_appended_one(tmp_path: Path) -> None:
    write_runs(tmp_path)
    index = EventIndex(tmp_path)
    rows, heads = index.rows(), index.heads()

    index.rebuild()
    assert (index.rows(), index.heads()) == (rows, heads)

    index.path.unlink()
    index.rebuild()
    assert (index.rows(), index.heads()) == (rows, heads)


def test_rebuilding_an_empty_root_gives_an_empty_index(tmp_path: Path) -> None:
    index = EventIndex(tmp_path)

    index.rebuild()

    assert (index.rows(), index.heads()) == ([], {})


def test_verify_uses_the_recorded_head_to_catch_an_edited_last_event(tmp_path: Path) -> None:
    write_runs(tmp_path)
    index = EventIndex(tmp_path)
    edit_last_line(RunLog(tmp_path, "run-a"))

    RunLog(tmp_path, "run-a").verify()
    with pytest.raises(ChainError):
        RunLog(tmp_path, "run-a", index).verify()


def test_verify_uses_the_recorded_head_to_catch_removed_trailing_events(tmp_path: Path) -> None:
    write_runs(tmp_path)
    log = RunLog(tmp_path, "run-b", EventIndex(tmp_path))
    lines = log.events_path.read_text().splitlines(keepends=True)
    log.events_path.write_text("".join(lines[:2]))

    with pytest.raises(ChainError):
        log.verify()


def test_a_log_with_an_edited_last_event_cannot_be_appended_to(tmp_path: Path) -> None:
    write_runs(tmp_path)
    edit_last_line(RunLog(tmp_path, "run-a"))
    log = RunLog(tmp_path, "run-a", EventIndex(tmp_path))

    with pytest.raises(ChainError):
        log.next_step  # noqa: B018


def test_rebuild_rejects_a_tampered_log_and_leaves_the_index_unchanged(tmp_path: Path) -> None:
    write_runs(tmp_path)
    index = EventIndex(tmp_path)
    rows, heads = index.rows(), index.heads()
    edit_last_line(RunLog(tmp_path, "run-c"))

    with pytest.raises(ChainError):
        index.rebuild()
    assert (index.rows(), index.heads()) == (rows, heads)


def test_a_started_run_records_the_genesis_head(tmp_path: Path) -> None:
    index = EventIndex(tmp_path)
    index.start_run("run-empty")

    assert index.head("run-empty") == GENESIS_HASH
    assert RunLog(tmp_path, "run-empty", index).head == GENESIS_HASH

    index.rebuild()
    assert index.head("run-empty") == GENESIS_HASH
    assert index.rows("run-empty") == []


def test_rebuild_rejects_a_deleted_log(tmp_path: Path) -> None:
    write_runs(tmp_path)
    index = EventIndex(tmp_path)
    RunLog(tmp_path, "run-c").events_path.unlink()

    with pytest.raises(LogError, match="run-c"):
        index.rebuild()


def test_the_index_rejects_a_second_event_for_the_same_step(tmp_path: Path) -> None:
    written = write_runs(tmp_path)
    event = written["run-a"][0]

    with pytest.raises(sqlite3.IntegrityError):
        EventIndex(tmp_path).record(event, event_hash(event))


def test_the_index_must_share_the_log_root(tmp_path: Path) -> None:
    with pytest.raises(LogError):
        RunLog(tmp_path / "logs", "run-a", EventIndex(tmp_path / "other"))
