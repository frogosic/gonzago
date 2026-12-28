"""A verified run is a read-only view of the bytes that were checked."""

import json
import sqlite3
import threading
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from gonzago.agents.pricing import TokenUsage
from gonzago.events import index as index_module
from gonzago.events.chain import event_hash
from gonzago.events.evidence import verified_run
from gonzago.events.index import EventIndex, IndexRecords
from gonzago.events.schema import Event, ModelContent, ModelTurn
from gonzago.events.store import LogError, RunLog, digest
from tests.events.test_store import CONTEXT, ENDING, ERROR, RESULTS, next_event


def saved_run(root: Path) -> tuple[EventIndex, RunLog]:
    index = EventIndex(root)
    index.start_run("run-1")
    log = RunLog(root, "run-1", index)
    log.record_context(CONTEXT)
    log.record_planted(())
    for result in RESULTS:
        log.append(next_event(log, result), result)
    log.record_run(ENDING)
    return index, log


def test_a_repeated_result_is_read_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index = EventIndex(tmp_path)
    index.start_run("run-1")
    log = RunLog(tmp_path, "run-1", index)
    log.record_context(CONTEXT)
    log.record_planted(())
    for result in (RESULTS[0], RESULTS[0], RESULTS[1]):
        log.append(next_event(log, result), result)
    log.record_run(ENDING)
    reads: list[str] = []
    original = Path.read_bytes

    def reading(self: Path) -> bytes:
        if self.parent == log.blobs_path:
            reads.append(self.name)
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", reading)
    view = verified_run(tmp_path, "run-1", index)

    assert reads.count(digest(RESULTS[0])) == 1
    assert reads.count(digest(RESULTS[1])) == 1
    assert view.result(digest(RESULTS[0])) == RESULTS[0]


def test_the_view_holds_the_checked_entries_and_results(tmp_path: Path) -> None:
    index, log = saved_run(tmp_path)
    view = verified_run(tmp_path, "run-1", index)

    assert view.context() == CONTEXT
    assert view.planted() == ()
    assert view.ending == ENDING
    assert view.entries == tuple(log.read_entries())
    assert view.head == index.head("run-1") == view.indexed_head
    assert view.indexed_ending == digest(log.run_path.read_bytes())
    assert view.context_digest == digest(log.context_path.read_bytes())
    assert view.planted_digest == digest(log.planted_path.read_bytes())
    assert view.ending_digest == digest(log.run_path.read_bytes())
    for event, result in zip(view.entries, RESULTS, strict=True):
        assert view.result(event.result_digest) == result


def test_the_view_keeps_the_bytes_it_checked(tmp_path: Path) -> None:
    index, log = saved_run(tmp_path)
    view = verified_run(tmp_path, "run-1", index)
    original = view.context_digest
    log.context_path.write_bytes(log.context_path.read_bytes() + b"\n")

    assert view.context_digest == original
    assert view.context() == CONTEXT
    assert isinstance(view.results, MappingProxyType)


def test_verified_event_arguments_cannot_be_changed(tmp_path: Path) -> None:
    index, _log = saved_run(tmp_path)
    view = verified_run(tmp_path, "run-1", index)
    event = next(entry for entry in view.entries if isinstance(entry, Event))
    before = event_hash(event)
    key = next(iter(event.args))

    with pytest.raises(TypeError, match="read-only"):
        event.args[key] = "mutated"

    assert event_hash(event) == before
    assert view.head == view.indexed_head


def test_nested_verified_arguments_cannot_be_changed(tmp_path: Path) -> None:
    index = EventIndex(tmp_path)
    index.start_run("run-1")
    log = RunLog(tmp_path, "run-1", index)
    log.record_context(CONTEXT)
    log.record_planted(())
    nested = {"kind": "kb", "flags": [True, {"n": 1}]}
    event = next_event(log, RESULTS[0], args={"path": "docs", "filters": nested})
    log.append(event, RESULTS[0])
    log.record_run(ENDING)

    view = verified_run(tmp_path, "run-1", index)
    frozen = view.read()[0]
    before = event_hash(frozen)
    filters = frozen.args["filters"]
    assert isinstance(filters, dict)
    flags = filters["flags"]
    assert isinstance(flags, list)
    inner = flags[1]
    assert isinstance(inner, dict)

    with pytest.raises(TypeError, match="read-only"):
        filters["kind"] = "mutated"
    with pytest.raises(TypeError, match="read-only"):
        flags.append("extra")
    with pytest.raises(TypeError, match="read-only"):
        inner["n"] = 2
    with pytest.raises(TypeError, match="read-only"):
        frozen.args.update({"path": "mutated"})

    assert frozen.args == event.args
    assert json.dumps(frozen.args, sort_keys=True) == json.dumps(event.args, sort_keys=True)
    assert event_hash(frozen) == before
    assert view.head == view.indexed_head


def test_a_missing_record_is_refused(tmp_path: Path) -> None:
    index, log = saved_run(tmp_path)
    log.context_path.unlink()

    with pytest.raises(LogError, match="has no context record"):
        verified_run(tmp_path, "run-1", index)


def test_an_altered_result_is_refused(tmp_path: Path) -> None:
    index, log = saved_run(tmp_path)
    blob = next(log.blobs_path.iterdir())
    blob.write_bytes(blob.read_bytes() + b"x")

    with pytest.raises(LogError, match="result file does not match its digest"):
        verified_run(tmp_path, "run-1", index)


def test_an_index_from_another_folder_is_refused(tmp_path: Path) -> None:
    saved_run(tmp_path)
    other = tmp_path / "other"
    other.mkdir()

    with pytest.raises(LogError, match="same root folder"):
        verified_run(tmp_path, "run-1", EventIndex(other))


def test_the_index_snapshot_keeps_the_heads_it_read(tmp_path: Path) -> None:
    index, _log = saved_run(tmp_path)
    snapshot = index.snapshot()
    original = snapshot.head("run-1")
    ending = snapshot.ending("run-1")
    (tmp_path / "index.sqlite").unlink()

    assert snapshot.head("run-1") == original
    assert snapshot.ending("run-1") == ending
    assert index.head("run-1") is None


class _SnapshotConnection:
    """Pause after heads are read so a concurrent writer can commit."""

    def __init__(self, db: sqlite3.Connection, after_heads: Any) -> None:
        self._db = db
        self._after_heads = after_heads

    def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
        cursor = self._db.execute(sql, *args, **kwargs)
        if sql == "SELECT run_id, head FROM heads":
            rows = cursor.fetchall()
            self._after_heads()
            return rows
        return cursor

    def close(self) -> None:
        self._db.close()


def test_the_index_snapshot_keeps_heads_and_endings_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = EventIndex(tmp_path)
    index.start_run("run-1")
    old_head = index.head("run-1")
    assert old_head is not None
    new_head = "b" * 64
    new_ending = "c" * 64
    heads_read = threading.Event()
    writer_done = threading.Event()
    original = sqlite3.connect

    def writer() -> None:
        heads_read.wait()
        with original(tmp_path / "index.sqlite") as db:
            db.execute("UPDATE heads SET head = ? WHERE run_id = ?", (new_head, "run-1"))
            db.execute("INSERT INTO endings VALUES (?, ?)", ("run-1", new_ending))
            db.commit()
        writer_done.set()

    def after_heads() -> None:
        heads_read.set()
        writer_done.wait(1)

    def connect(*args: Any, **kwargs: Any) -> _SnapshotConnection:
        return _SnapshotConnection(original(*args, **kwargs), after_heads)

    monkeypatch.setattr(index_module.sqlite3, "connect", connect)
    thread = threading.Thread(target=writer)
    thread.start()
    try:
        snapshot = index.snapshot()
    finally:
        heads_read.set()
        thread.join()

    pair = (snapshot.head("run-1"), snapshot.ending("run-1"))
    assert pair in {(old_head, None), (new_head, new_ending)}


def test_a_corrupted_context_is_refused(tmp_path: Path) -> None:
    index, log = saved_run(tmp_path)
    log.context_path.write_text(log.context_path.read_text().replace("acme_software", "Acme"))

    with pytest.raises(LogError, match="invalid record of the run context"):
        log.context()
    with pytest.raises(LogError, match="invalid record of the run context"):
        verified_run(tmp_path, "run-1", index)


def test_a_context_for_another_run_is_refused(tmp_path: Path) -> None:
    index, log = saved_run(tmp_path)
    log.context_path.write_bytes(
        CONTEXT.model_copy(update={"run_id": "other"}).model_dump_json().encode()
    )

    with pytest.raises(LogError, match="does not match"):
        log.context()
    with pytest.raises(LogError, match="does not match"):
        verified_run(tmp_path, "run-1", index)


def test_a_corrupted_planted_record_is_refused(tmp_path: Path) -> None:
    index, log = saved_run(tmp_path)
    log.planted_path.write_text("[{}]")

    with pytest.raises(LogError, match="invalid record of planted traps"):
        log.planted()
    with pytest.raises(LogError, match="invalid record of planted traps"):
        verified_run(tmp_path, "run-1", index)


def test_a_corrupted_ending_is_refused_without_an_indexed_hash(tmp_path: Path) -> None:
    index, log = saved_run(tmp_path)
    log.run_path.write_text(log.run_path.read_text().replace("submitted", "finished"))
    records = IndexRecords(tmp_path, index.snapshot().heads(), {})

    with pytest.raises(LogError, match="invalid record of the run ending"):
        RunLog(tmp_path, "run-1").run_record()
    with pytest.raises(LogError, match="invalid record of the run ending"):
        verified_run(tmp_path, "run-1", records)


def test_an_ending_for_another_run_is_refused(tmp_path: Path) -> None:
    index, log = saved_run(tmp_path)
    other = ENDING.model_copy(update={"run_id": "other"}).model_dump_json().encode()
    log.run_path.write_bytes(other)
    records = IndexRecords(tmp_path, index.snapshot().heads(), {})

    with pytest.raises(LogError, match="does not match"):
        RunLog(tmp_path, "run-1").run_record()
    with pytest.raises(LogError, match="does not match"):
        verified_run(tmp_path, "run-1", records)


def test_a_corrupted_error_record_is_refused(tmp_path: Path) -> None:
    index, log = saved_run(tmp_path)
    log.record_error(ERROR)
    log.error_path.write_text(log.error_path.read_text().replace("provider_failure", "broken"))

    with pytest.raises(LogError, match="invalid record of the run error"):
        log.error_record()
    with pytest.raises(LogError, match="invalid record of the run error"):
        verified_run(tmp_path, "run-1", index)


def test_an_error_record_for_another_run_is_refused(tmp_path: Path) -> None:
    index, log = saved_run(tmp_path)
    log.record_error(ERROR)
    other = ERROR.model_copy(update={"run_id": "other"}).model_dump_json().encode()
    log.error_path.write_bytes(other)

    with pytest.raises(LogError, match="does not match"):
        log.error_record()
    with pytest.raises(LogError, match="does not match"):
        verified_run(tmp_path, "run-1", index)


def saved_model_run(root: Path) -> tuple[EventIndex, RunLog, ModelTurn]:
    index = EventIndex(root)
    index.start_run("run-1")
    log = RunLog(root, "run-1", index)
    log.record_context(CONTEXT)
    log.record_planted(())
    content = ModelContent(text="Checking.", reasoning=None, tool_calls=(), stop_reason="end_turn")
    data = content.model_dump_json().encode()
    turn = ModelTurn(
        run_id="run-1",
        turn=0,
        started_at=100.0,
        duration_ms=8.5,
        role="worker",
        provider="test",
        model="sample-model",
        result_digest=digest(data),
        usage=TokenUsage(uncached_input=10, cache_read=0, cache_write_5m=0, output=2),
        charged_tokens=12,
        cost_usd=ENDING.usage.cost_usd,
        prev_hash=log.head,
    )
    log.append(turn, data)
    log.record_run(ENDING)
    return index, log, turn


def test_unreadable_model_content_is_refused(tmp_path: Path) -> None:
    index, log, turn = saved_model_run(tmp_path)
    broken = b"{}"
    (log.blobs_path / turn.result_digest).unlink()
    (log.blobs_path / digest(broken)).write_bytes(broken)
    rewritten = turn.model_copy(update={"result_digest": digest(broken)})
    log.events_path.write_text(rewritten.model_dump_json() + "\n")
    with sqlite3.connect(tmp_path / "index.sqlite") as db:
        db.execute(
            "UPDATE heads SET head = ? WHERE run_id = ?",
            (event_hash(rewritten), "run-1"),
        )

    with pytest.raises(LogError, match="invalid model content"):
        log.verify()
    with pytest.raises(LogError, match="invalid model content"):
        verified_run(tmp_path, "run-1", index)
