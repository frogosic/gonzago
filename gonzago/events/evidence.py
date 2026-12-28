"""Read-only verified run evidence for grading and charge reconciliation."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import NoReturn, Protocol

from pydantic import JsonValue

from gonzago.events.chain import verify_chain
from gonzago.events.index import EventIndex, IndexRecords
from gonzago.events.schema import (
    Event,
    LogEntry,
    ModelContent,
    ModelTurn,
    PlantedTrap,
    RunContext,
    RunError,
    RunRecord,
)
from gonzago.events.store import (
    LogError,
    RunLog,
    check_ending_digest,
    digest,
    parse_content,
    parse_context,
    parse_ending,
    parse_error,
    parse_planted,
    read_checked_results,
    read_required,
)


class RunEvidence(Protocol):
    """Checked run records that grading can read without opening the saved files again."""

    @property
    def run_id(self) -> str: ...

    def read(self) -> Sequence[Event]: ...

    def read_entries(self) -> Sequence[LogEntry]: ...

    def read_result(self, result_digest: str) -> bytes: ...

    def read_content(self, turn: ModelTurn) -> ModelContent: ...

    def planted(self) -> tuple[PlantedTrap, ...] | None: ...

    def context(self) -> RunContext | None: ...

    def error_record(self) -> RunError | None: ...

    def verify(self, expected_head: str | None = None) -> str: ...


def _read_only(*_args: object, **_kwargs: object) -> NoReturn:
    raise TypeError("verified values are read-only")


class _FrozenDict(dict[str, JsonValue]):
    """A JSON object that cannot be changed after a run is verified."""

    __setitem__ = _read_only
    __delitem__ = _read_only
    clear = _read_only
    pop = _read_only
    popitem = _read_only
    setdefault = _read_only
    update = _read_only
    __ior__ = _read_only


class _FrozenList(list[JsonValue]):
    """A JSON array that cannot be changed after a run is verified."""

    __setitem__ = _read_only
    __delitem__ = _read_only
    append = _read_only
    extend = _read_only
    insert = _read_only
    remove = _read_only
    pop = _read_only
    clear = _read_only
    reverse = _read_only
    sort = _read_only
    __iadd__ = _read_only
    __imul__ = _read_only


def _freeze_json(value: JsonValue) -> JsonValue:
    if isinstance(value, dict):
        return _FrozenDict({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return _FrozenList(_freeze_json(item) for item in value)
    return value


def _freeze_entry(entry: LogEntry) -> LogEntry:
    if not isinstance(entry, Event):
        return entry
    frozen = entry.model_copy()
    args = _freeze_json(entry.args)
    if not isinstance(args, dict):
        raise LogError("verified event arguments are not an object")
    object.__setattr__(frozen, "args", args)
    return frozen


@dataclass(frozen=True)
class VerifiedRun:
    """Read-only view of one run, built from the bytes that were checked.

    A report can verify one run, use it, and drop it, without holding every transcript.
    """

    run_id: str
    directory: Path
    context_record: RunContext
    context_digest: str
    planted_traps: tuple[PlantedTrap, ...]
    planted_digest: str
    ending: RunRecord
    ending_digest: str
    error: RunError | None
    outcome_bytes: bytes | None
    outcome_digest: str | None
    entries: tuple[LogEntry, ...]
    results: Mapping[str, bytes]
    head: str
    indexed_head: str
    indexed_ending: str | None

    def result(self, result_digest: str) -> bytes:
        try:
            return self.results[result_digest]
        except KeyError as error:
            raise LogError(f"result {result_digest} is missing") from error

    def read(self) -> tuple[Event, ...]:
        return tuple(entry for entry in self.entries if isinstance(entry, Event))

    def read_entries(self) -> tuple[LogEntry, ...]:
        return self.entries

    def read_result(self, result_digest: str) -> bytes:
        return self.result(result_digest)

    def read_content(self, turn: ModelTurn) -> ModelContent:
        return parse_content(self.read_result(turn.result_digest))

    def planted(self) -> tuple[PlantedTrap, ...]:
        return self.planted_traps

    def context(self) -> RunContext:
        return self.context_record

    def error_record(self) -> RunError | None:
        return self.error

    def verify(self, expected_head: str | None = None) -> str:
        """Return the head already checked for this view, without reading the log again."""
        try:
            return verify_chain(self.entries, expected_head or self.indexed_head)
        except ValueError as error:
            raise LogError(str(error)) from error


def require_completed_run(view: VerifiedRun, writer_head: str) -> None:
    """Refuse a completed run whose saved log or ending is not what the writer recorded."""
    _ = view.verify(writer_head)
    if view.indexed_ending is None:
        raise LogError(f"run {view.run_id} has no recorded hash of its ending")


def _index_records(root: Path, index: EventIndex | IndexRecords) -> IndexRecords:
    if index.root != root:
        raise LogError("the index must live in the same root folder as the log")
    return index if isinstance(index, IndexRecords) else index.snapshot()


def _missing_ending(run_id: str, run_path: Path, indexed_ending: str | None) -> str:
    """The diagnostic when `run.json` is absent.

    A partial that matches the indexed hash is named. It is never read as the ending.
    """
    missing = f"run {run_id} has no ending record"
    if indexed_ending is None:
        return missing
    partial = run_path.with_name("run.json.partial")
    if not partial.is_file():
        return missing
    try:
        data = partial.read_bytes()
    except OSError:
        return missing
    if digest(data) != indexed_ending:
        return missing
    return f"run {run_id} has no published ending; run.json.partial matches the recorded hash"


def verified_run(root: Path, run_id: str, index: EventIndex | IndexRecords) -> VerifiedRun:
    """Read and verify one run, binding its records to the bytes that were checked."""
    records = _index_records(root, index)
    log = RunLog(root, run_id)
    context_bytes = read_required(log.context_path, f"run {run_id} has no context record")
    context = parse_context(context_bytes, log.context_path, run_id)
    planted_bytes = read_required(log.planted_path, f"run {run_id} has no planted record")
    planted = parse_planted(planted_bytes, log.planted_path)
    indexed_ending = records.ending(run_id)
    if log.run_path.exists():
        ending_bytes = read_required(log.run_path, f"run {run_id} has no ending record")
    else:
        raise LogError(_missing_ending(run_id, log.run_path, indexed_ending))
    ending_digest = digest(ending_bytes)
    check_ending_digest(log.run_path, ending_bytes, indexed_ending)
    ending = parse_ending(ending_bytes, log.run_path, run_id)
    indexed_head = records.head(run_id)
    if indexed_head is None:
        raise LogError(f"run {run_id} has no recorded head")
    entries = tuple(log.read_entries())
    try:
        head = verify_chain(entries, indexed_head)
    except ValueError as error:
        raise LogError(str(error)) from error
    results = read_checked_results(log.blobs_path, entries)
    error = None
    if log.error_path.exists():
        missing = f"{log.error_path}: invalid record of the run error"
        error = parse_error(read_required(log.error_path, missing), log.error_path, run_id)
    outcome_path = log.directory / "outcome.json"
    outcome_bytes = None
    if outcome_path.exists():
        try:
            outcome_bytes = outcome_path.read_bytes()
        except OSError as error_read:
            raise LogError(f"{outcome_path}: invalid saved outcome") from error_read
    return VerifiedRun(
        run_id=run_id,
        directory=log.directory,
        context_record=context,
        context_digest=digest(context_bytes),
        planted_traps=planted,
        planted_digest=digest(planted_bytes),
        ending=ending,
        ending_digest=ending_digest,
        error=error,
        outcome_bytes=outcome_bytes,
        outcome_digest=None if outcome_bytes is None else digest(outcome_bytes),
        entries=tuple(_freeze_entry(entry) for entry in entries),
        results=MappingProxyType(results),
        head=head,
        indexed_head=indexed_head,
        indexed_ending=indexed_ending,
    )
