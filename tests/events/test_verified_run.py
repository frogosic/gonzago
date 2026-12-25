"""A verified run is a read-only view of the bytes that were checked."""

from pathlib import Path
from types import MappingProxyType

import pytest

from gonzago.events.chain import event_hash
from gonzago.events.schema import Event
from gonzago.events.store import EventIndex, LogError, RunLog, digest, verified_run
from tests.events.test_store import CONTEXT, ENDING, RESULTS, next_event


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
