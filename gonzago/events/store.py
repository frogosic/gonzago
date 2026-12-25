import hashlib
import re
import sqlite3
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple, Protocol, SupportsIndex

from pydantic import JsonValue, RootModel, TypeAdapter, ValidationError

from gonzago.events.chain import GENESIS_HASH, event_hash, verify_chain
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

_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
_PLANTED = TypeAdapter(tuple[PlantedTrap, ...])
_CONTEXT = TypeAdapter(RunContext)
_RUN = TypeAdapter(RunRecord)
_ERROR = TypeAdapter(RunError)


class LogError(ValueError):
    pass


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _content(data: bytes) -> ModelContent:
    try:
        return ModelContent.model_validate_json(data)
    except ValidationError as error:
        raise LogError("invalid model content") from error


class IndexRow(NamedTuple):
    run_id: str
    step: int
    started_at: float
    role: str
    tool: str
    event_hash: str


class TurnRow(NamedTuple):
    run_id: str
    turn: int
    started_at: float
    role: str
    provider: str
    model: str
    event_hash: str


class IndexRecords:
    """Heads and ending hashes read once from the experiment index."""

    def __init__(self, root: Path, heads: Mapping[str, str], endings: Mapping[str, str]) -> None:
        self.root = root
        self.path = root / "index.sqlite"
        self._heads = MappingProxyType(dict(heads))
        self._endings = MappingProxyType(dict(endings))

    def head(self, run_id: str) -> str | None:
        return self._heads.get(run_id)

    def ending(self, run_id: str) -> str | None:
        """Hash of the run's ending record, or None if the index has none."""
        return self._endings.get(run_id)

    def heads(self) -> dict[str, str]:
        return dict(self._heads)


class EventIndex:
    """SQLite index over the run logs in one root folder.

    The ``events`` and ``turns`` tables can be rebuilt from the logs.
    The ``heads`` table is the independent record of each run's last event hash,
    so a rebuild checks the logs against it instead of overwriting it.
    The ``endings`` table is the independent record of each run ending's hash.
    A rebuild leaves it unchanged.
    Reading never writes to the file, so checking a saved experiment leaves it as it was.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.path = root / "index.sqlite"

    def record(self, event: LogEntry, new_head: str) -> None:
        with self._connect() as db:
            self._insert(db, event, new_head)

    def start_run(self, run_id: str) -> None:
        """Record the genesis head so a run with no events can still be verified."""
        if not _RUN_ID.fullmatch(run_id):
            raise LogError(f"invalid run_id {run_id!r}")
        with self._connect() as db:
            if self._head(db, run_id) is not None:
                raise LogError(f"run {run_id} already has a recorded head")
            db.execute("INSERT INTO heads VALUES (?, ?)", (run_id, GENESIS_HASH))

    def head(self, run_id: str) -> str | None:
        rows = self._read("heads", "SELECT head FROM heads WHERE run_id = ?", (run_id,))
        return str(rows[0][0]) if rows else None

    def record_ending(self, run_id: str, ending_digest: str) -> None:
        with self._connect() as db:
            db.execute("INSERT INTO endings VALUES (?, ?)", (run_id, ending_digest))

    def ending(self, run_id: str) -> str | None:
        """Hash of the run's ending record, or None if the index has none."""
        rows = self._read("endings", "SELECT digest FROM endings WHERE run_id = ?", (run_id,))
        return str(rows[0][0]) if rows else None

    def rows(self, run_id: str | None = None) -> list[IndexRow]:
        query = "SELECT run_id, step, started_at, role, tool, event_hash FROM events"
        if run_id is None:
            rows = self._read("events", f"{query} ORDER BY run_id, step")
        else:
            rows = self._read("events", f"{query} WHERE run_id = ? ORDER BY step", (run_id,))
        return [IndexRow(*row) for row in rows]

    def turn_rows(self, run_id: str | None = None) -> list[TurnRow]:
        query = "SELECT run_id, turn, started_at, role, provider, model, event_hash FROM turns"
        if run_id is None:
            rows = self._read("turns", f"{query} ORDER BY run_id, turn")
        else:
            rows = self._read("turns", f"{query} WHERE run_id = ? ORDER BY turn", (run_id,))
        return [TurnRow(*row) for row in rows]

    def heads(self) -> dict[str, str]:
        return dict(self._read("heads", "SELECT run_id, head FROM heads"))

    def snapshot(self) -> IndexRecords:
        """Read every recorded head and ending hash in one connection and one snapshot."""
        if not self.path.exists():
            raise LogError(f"{self.path}: the experiment index is missing")
        location = f"{self.path.resolve().as_uri()}?mode=ro"
        with closing(sqlite3.connect(location, uri=True)) as db:
            db.execute("BEGIN")
            tables = {
                str(row[0])
                for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            }
            heads = (
                {
                    str(run_id): str(head)
                    for run_id, head in db.execute("SELECT run_id, head FROM heads")
                }
                if "heads" in tables
                else {}
            )
            endings = (
                {
                    str(run_id): str(digest)
                    for run_id, digest in db.execute("SELECT run_id, digest FROM endings")
                }
                if "endings" in tables
                else {}
            )
            db.execute("COMMIT")
        return IndexRecords(self.root, heads, endings)

    def rebuild(self) -> None:
        """Recreate the event rows from the logs, checking each run against its head.

        Runs without a recorded head have their current head recorded. Any mismatch
        or missing log raises and leaves the index unchanged.
        """
        logs = sorted(path.parent.name for path in self.root.glob("*/events.jsonl"))
        with self._connect() as db:
            recorded = {
                str(row[0]): str(row[1]) for row in db.execute("SELECT run_id, head FROM heads")
            }
            missing = sorted(
                run_id
                for run_id, head in recorded.items()
                if run_id not in logs and head != GENESIS_HASH
            )
            if missing:
                raise LogError(f"runs with a recorded head but no log: {', '.join(missing)}")
            db.execute("DELETE FROM events")
            db.execute("DELETE FROM turns")
            for run_id in logs:
                events = RunLog(self.root, run_id).read_entries()
                verify_chain(events, expected_head=recorded.get(run_id))
                for event in events:
                    self._insert(db, event, event_hash(event))

    def _read(self, table: str, query: str, values: tuple[str, ...] = ()) -> list[Any]:
        """Rows from a read-only connection; none when the file or the table is missing."""
        if not self.path.exists():
            return []
        location = f"{self.path.resolve().as_uri()}?mode=ro"
        with closing(sqlite3.connect(location, uri=True)) as db:
            named = "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?"
            if db.execute(named, (table,)).fetchone() is None:
                return []
            return db.execute(query, values).fetchall()

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection]:
        self.root.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, autocommit=False)
        try:
            with db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS events (run_id TEXT NOT NULL,"
                    " step INTEGER NOT NULL, started_at REAL NOT NULL, role TEXT NOT NULL,"
                    " tool TEXT NOT NULL, event_hash TEXT NOT NULL,"
                    " PRIMARY KEY (run_id, step))"
                )
                db.execute(
                    "CREATE TABLE IF NOT EXISTS turns (run_id TEXT NOT NULL,"
                    " turn INTEGER NOT NULL, started_at REAL NOT NULL, role TEXT NOT NULL,"
                    " provider TEXT NOT NULL, model TEXT NOT NULL, event_hash TEXT NOT NULL,"
                    " PRIMARY KEY (run_id, turn))"
                )
                db.execute(
                    "CREATE TABLE IF NOT EXISTS heads (run_id TEXT PRIMARY KEY, head TEXT NOT NULL)"
                )
                db.execute(
                    "CREATE TABLE IF NOT EXISTS endings"
                    " (run_id TEXT PRIMARY KEY, digest TEXT NOT NULL)"
                )
                yield db
        finally:
            db.close()

    @staticmethod
    def _head(db: sqlite3.Connection, run_id: str) -> str | None:
        row = db.execute("SELECT head FROM heads WHERE run_id = ?", (run_id,)).fetchone()
        return None if row is None else str(row[0])

    @staticmethod
    def _insert(db: sqlite3.Connection, event: LogEntry, new_head: str) -> None:
        if isinstance(event, ModelTurn):
            db.execute(
                "INSERT INTO turns VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    event.run_id,
                    event.turn,
                    event.started_at,
                    event.role,
                    event.provider,
                    event.model,
                    new_head,
                ),
            )
        else:
            db.execute(
                "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?)",
                (event.run_id, event.step, event.started_at, event.role, event.tool, new_head),
            )
        db.execute(
            "INSERT INTO heads VALUES (?, ?)"
            " ON CONFLICT (run_id) DO UPDATE SET head = excluded.head",
            (event.run_id, new_head),
        )


class RunLog:
    """Append-only log with tool results and model replies stored by digest.

    Assumes a single writer per run: the head and next step are cached after the
    first read, so a second writer on the same run would fork the chain.
    """

    def __init__(self, root: Path, run_id: str, index: EventIndex | None = None) -> None:
        if not _RUN_ID.fullmatch(run_id):
            raise LogError(f"invalid run_id {run_id!r}")
        if index is not None and index.root != root:
            raise LogError("the index must live in the same root folder as the log")
        self.run_id = run_id
        self.directory = root / run_id
        self.events_path = self.directory / "events.jsonl"
        self.blobs_path = self.directory / "blobs"
        self.planted_path = self.directory / "planted.json"
        self.context_path = self.directory / "context.json"
        self.run_path = self.directory / "run.json"
        self.error_path = self.directory / "error.json"
        self._index = index
        self._state: tuple[str, int, int] | None = None

    @property
    def head(self) -> str:
        """Hash of the last event; the ``prev_hash`` the next event needs."""
        return self._load()[0]

    @property
    def next_step(self) -> int:
        return self._load()[1]

    @property
    def next_turn(self) -> int:
        return self._load()[2]

    def append(self, event: LogEntry, result: bytes) -> str:
        head, next_step, next_turn = self._load()
        if event.run_id != self.run_id:
            raise LogError(f"event run_id {event.run_id!r} does not match {self.run_id!r}")
        if isinstance(event, ModelTurn):
            if event.turn != next_turn:
                raise LogError(f"model turn is {event.turn}, expected {next_turn}")
            _content(result)
            next_turn += 1
        else:
            if event.step != next_step:
                raise LogError(f"event step is {event.step}, expected {next_step}")
            next_step += 1
        if event.prev_hash != head:
            raise LogError("event prev_hash does not match the log head")
        if digest(result) != event.result_digest:
            raise LogError("result does not match the event's result_digest")

        self._write_blob(event.result_digest, result)
        with self.events_path.open("a", encoding="utf-8") as file:
            file.write(event.model_dump_json() + "\n")

        new_head = event_hash(event)
        if self._index is not None:
            self._index.record(event, new_head)
        self._state = (new_head, next_step, next_turn)
        return new_head

    def record_planted(self, planted: Sequence[PlantedTrap]) -> None:
        """Record what was planted in this run, once, before its first event.

        A control run records an empty list, so it differs from a run with no record.
        """
        if self.planted_path.exists():
            raise LogError(f"run {self.run_id} already records what was planted")
        if self.read_entries():
            raise LogError("what was planted must be recorded before the run's first event")
        self.directory.mkdir(parents=True, exist_ok=True)
        partial = self.planted_path.with_name("planted.json.partial")
        partial.write_bytes(_PLANTED.dump_json(tuple(planted)))
        partial.replace(self.planted_path)

    def planted(self) -> tuple[PlantedTrap, ...] | None:
        """What was planted in this run, or None if the run has no record of it."""
        if not self.planted_path.exists():
            return None
        try:
            return _PLANTED.validate_json(self.planted_path.read_bytes())
        except ValidationError as error:
            raise LogError(f"{self.planted_path}: invalid record of planted traps") from error

    def record_context(self, context: RunContext) -> None:
        """Record run identity and versions, once, before the first event."""
        if context.run_id != self.run_id:
            raise LogError(f"run context {context.run_id!r} does not match {self.run_id!r}")
        if self.context_path.exists():
            raise LogError(f"run {self.run_id} already records its context")
        if self.read_entries():
            raise LogError("run context must be recorded before the run's first event")
        self.directory.mkdir(parents=True, exist_ok=True)
        partial = self.context_path.with_name("context.json.partial")
        partial.write_bytes(_CONTEXT.dump_json(context))
        partial.replace(self.context_path)

    def context(self) -> RunContext | None:
        """Run identity and versions, or None if the run has no context record."""
        if not self.context_path.exists():
            return None
        try:
            context = _CONTEXT.validate_json(self.context_path.read_bytes())
        except ValidationError as error:
            raise LogError(f"{self.context_path}: invalid record of the run context") from error
        if context.run_id != self.run_id:
            raise LogError(
                f"{self.context_path}: run_id {context.run_id!r} does not match {self.run_id!r}"
            )
        return context

    def record_error(self, record: RunError) -> None:
        """Record sanitized failure details, once, when the run stops with an error."""
        if record.run_id != self.run_id:
            raise LogError(f"run error {record.run_id!r} does not match {self.run_id!r}")
        if self.error_path.exists():
            raise LogError(f"run {self.run_id} already records its error")
        self.directory.mkdir(parents=True, exist_ok=True)
        partial = self.error_path.with_name("error.json.partial")
        partial.write_bytes(_ERROR.dump_json(record))
        partial.replace(self.error_path)

    def error_record(self) -> RunError | None:
        """Sanitized failure details, or None if the run has no error record."""
        if not self.error_path.exists():
            return None
        try:
            record = _ERROR.validate_json(self.error_path.read_bytes())
        except ValidationError as error:
            raise LogError(f"{self.error_path}: invalid record of the run error") from error
        if record.run_id != self.run_id:
            raise LogError(
                f"{self.error_path}: run_id {record.run_id!r} does not match {self.run_id!r}"
            )
        return record

    def record_run(self, record: RunRecord) -> None:
        """Record how this run ended, once, after the worker stops.

        The hash is recorded before the file is published, so an interruption
        never leaves an ending without its hash.
        """
        if record.run_id != self.run_id:
            raise LogError(f"run record {record.run_id!r} does not match {self.run_id!r}")
        if self.run_path.exists() or self._recorded_ending() is not None:
            raise LogError(f"run {self.run_id} already records its ending")
        data = _RUN.dump_json(record)
        self.directory.mkdir(parents=True, exist_ok=True)
        partial = self.run_path.with_name("run.json.partial")
        partial.write_bytes(data)
        if self._index is not None:
            self._index.record_ending(self.run_id, digest(data))
        partial.replace(self.run_path)

    def run_record(self) -> RunRecord | None:
        """How this run ended, or None if the run has no ending record.

        The file must match the hash recorded in the index. Without an index or a
        recorded hash, there is nothing to check it against.
        """
        if not self.run_path.exists():
            return None
        data = self.run_path.read_bytes()
        recorded = self._recorded_ending()
        if recorded is not None and digest(data) != recorded:
            raise LogError(f"{self.run_path}: the run ending does not match its recorded hash")
        try:
            record = _RUN.validate_json(data)
        except ValidationError as error:
            raise LogError(f"{self.run_path}: invalid record of the run ending") from error
        if record.run_id != self.run_id:
            raise LogError(
                f"{self.run_path}: run_id {record.run_id!r} does not match {self.run_id!r}"
            )
        return record

    def read(self) -> list[Event]:
        """Tool calls only, for scenario checks and trap detection."""
        return [entry for entry in self.read_entries() if isinstance(entry, Event)]

    def read_entries(self) -> list[LogEntry]:
        """All tool calls and model turns in chain order."""
        if not self.events_path.exists():
            return []
        events: list[LogEntry] = []
        with self.events_path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                try:
                    events.append(RootModel[LogEntry].model_validate_json(line).root)
                except ValidationError as error:
                    raise LogError(f"{self.events_path}:{line_number}: invalid event") from error
        return events

    def read_content(self, turn: ModelTurn) -> ModelContent:
        return _content(self.read_result(turn.result_digest))

    def read_result(self, result_digest: str) -> bytes:
        if not _SHA256_HEX.fullmatch(result_digest):
            raise LogError(f"invalid result digest {result_digest!r}")
        data = (self.blobs_path / result_digest).read_bytes()
        if digest(data) != result_digest:
            raise LogError(f"result {result_digest} does not match its digest")
        return data

    def verify(self, expected_head: str | None = None) -> str:
        """Verify the chain and every stored result; return the head.

        Without ``expected_head``, the head recorded in the index is used, if any.
        """
        events = self.read_entries()
        head = verify_chain(events, expected_head or self._recorded_head())
        for position, event in enumerate(events):
            path = self.blobs_path / event.result_digest
            if not path.is_file():
                raise LogError(f"event {position}: result {event.result_digest} is missing")
            data = path.read_bytes()
            if digest(data) != event.result_digest:
                raise LogError(f"event {position}: result file does not match its digest")
            if isinstance(event, ModelTurn):
                _content(data)
        return head

    def _recorded_head(self) -> str | None:
        return None if self._index is None else self._index.head(self.run_id)

    def _recorded_ending(self) -> str | None:
        return None if self._index is None else self._index.ending(self.run_id)

    def _load(self) -> tuple[str, int, int]:
        if self._state is None:
            events = self.read_entries()
            turns = sum(isinstance(event, ModelTurn) for event in events)
            self._state = (verify_chain(events, self._recorded_head()), len(events) - turns, turns)
        return self._state

    def _write_blob(self, result_digest: str, result: bytes) -> None:
        path = self.blobs_path / result_digest
        if path.exists():
            return
        self.blobs_path.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f"{result_digest}.partial")
        partial.write_bytes(result)
        partial.replace(path)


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


class _FrozenDict(dict[str, JsonValue]):
    """A JSON object that cannot be changed after a run is verified."""

    def _refuse(self, *args: object, **kwargs: object) -> None:
        raise TypeError("verified values are read-only")

    def __setitem__(self, key: str, value: JsonValue) -> None:
        self._refuse()

    def __delitem__(self, key: str) -> None:
        self._refuse()

    def clear(self) -> None:
        self._refuse()

    def pop(self, key: str, default: JsonValue | None = None) -> JsonValue:  # type: ignore[override]
        self._refuse()
        raise AssertionError

    def popitem(self) -> tuple[str, JsonValue]:
        self._refuse()
        raise AssertionError

    def setdefault(self, key: str, default: JsonValue | None = None) -> JsonValue:
        self._refuse()
        raise AssertionError

    def update(self, *args: object, **kwargs: object) -> None:  # type: ignore[override]
        self._refuse()

    def __ior__(self, other: object) -> _FrozenDict:  # type: ignore[override, misc]
        self._refuse()
        raise AssertionError


class _FrozenList(list[JsonValue]):
    """A JSON array that cannot be changed after a run is verified."""

    def _refuse(self, *args: object, **kwargs: object) -> None:
        raise TypeError("verified values are read-only")

    def __setitem__(self, index: object, value: object) -> None:  # type: ignore[override]
        self._refuse()

    def __delitem__(self, index: object) -> None:  # type: ignore[override]
        self._refuse()

    def append(self, value: JsonValue) -> None:
        self._refuse()

    def extend(self, values: Iterator[JsonValue] | Sequence[JsonValue]) -> None:  # type: ignore[override]
        self._refuse()

    def insert(self, index: SupportsIndex, value: JsonValue) -> None:
        self._refuse()

    def remove(self, value: JsonValue) -> None:
        self._refuse()

    def pop(self, index: SupportsIndex = -1) -> JsonValue:
        self._refuse()
        raise AssertionError

    def clear(self) -> None:
        self._refuse()

    def reverse(self) -> None:
        self._refuse()

    def sort(self, *args: object, **kwargs: object) -> None:  # type: ignore[override]
        self._refuse()

    def __iadd__(self, values: Sequence[JsonValue]) -> _FrozenList:  # type: ignore[misc]
        self._refuse()
        raise AssertionError

    def __imul__(self, count: SupportsIndex) -> _FrozenList:
        self._refuse()
        raise AssertionError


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
        return _content(self.read_result(turn.result_digest))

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


def _read_required(path: Path, missing: str) -> bytes:
    if not path.exists():
        raise LogError(missing)
    try:
        return path.read_bytes()
    except OSError as error:
        raise LogError(missing) from error


def _parse_context(data: bytes, path: Path, run_id: str) -> RunContext:
    try:
        context = _CONTEXT.validate_json(data)
    except ValidationError as error:
        raise LogError(f"{path}: invalid record of the run context") from error
    if context.run_id != run_id:
        raise LogError(f"{path}: run_id {context.run_id!r} does not match {run_id!r}")
    return context


def _parse_planted(data: bytes, path: Path) -> tuple[PlantedTrap, ...]:
    try:
        return _PLANTED.validate_json(data)
    except ValidationError as error:
        raise LogError(f"{path}: invalid record of planted traps") from error


def _parse_ending(data: bytes, path: Path, run_id: str) -> RunRecord:
    try:
        ending = _RUN.validate_json(data)
    except ValidationError as error:
        raise LogError(f"{path}: invalid record of the run ending") from error
    if ending.run_id != run_id:
        raise LogError(f"{path}: run_id {ending.run_id!r} does not match {run_id!r}")
    return ending


def _index_records(root: Path, index: EventIndex | IndexRecords) -> IndexRecords:
    if index.root != root:
        raise LogError("the index must live in the same root folder as the log")
    return index if isinstance(index, IndexRecords) else index.snapshot()


def _parse_error(data: bytes, path: Path, run_id: str) -> RunError:
    try:
        record = _ERROR.validate_json(data)
    except ValidationError as error:
        raise LogError(f"{path}: invalid record of the run error") from error
    if record.run_id != run_id:
        raise LogError(f"{path}: run_id {record.run_id!r} does not match {run_id!r}")
    return record


def verified_run(root: Path, run_id: str, index: EventIndex | IndexRecords) -> VerifiedRun:
    """Read and verify one run, binding its records to the bytes that were checked."""
    records = _index_records(root, index)
    log = RunLog(root, run_id)
    context_bytes = _read_required(log.context_path, f"run {run_id} has no context record")
    context = _parse_context(context_bytes, log.context_path, run_id)
    planted_bytes = _read_required(log.planted_path, f"run {run_id} has no planted record")
    planted = _parse_planted(planted_bytes, log.planted_path)
    ending_bytes = _read_required(log.run_path, f"run {run_id} has no ending record")
    ending_digest = digest(ending_bytes)
    indexed_ending = records.ending(run_id)
    if indexed_ending is not None and ending_digest != indexed_ending:
        raise LogError(f"{log.run_path}: the run ending does not match its recorded hash")
    ending = _parse_ending(ending_bytes, log.run_path, run_id)
    indexed_head = records.head(run_id)
    if indexed_head is None:
        raise LogError(f"run {run_id} has no recorded head")
    entries = tuple(log.read_entries())
    try:
        head = verify_chain(entries, indexed_head)
    except ValueError as error:
        raise LogError(str(error)) from error
    results: dict[str, bytes] = {}
    for position, event in enumerate(entries):
        path = log.blobs_path / event.result_digest
        if not path.is_file():
            raise LogError(f"event {position}: result {event.result_digest} is missing")
        data = path.read_bytes()
        if digest(data) != event.result_digest:
            raise LogError(f"event {position}: result file does not match its digest")
        if isinstance(event, ModelTurn):
            _content(data)
        results[event.result_digest] = data
    error = None
    if log.error_path.exists():
        missing = f"{log.error_path}: invalid record of the run error"
        error = _parse_error(_read_required(log.error_path, missing), log.error_path, run_id)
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
