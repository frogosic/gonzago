"""SQLite index of run heads, endings, tool steps and model turns."""

import sqlite3
from collections.abc import Generator, Mapping
from contextlib import closing, contextmanager
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple

from gonzago.events.chain import GENESIS_HASH, event_hash, verify_chain
from gonzago.events.schema import LogEntry, ModelTurn
from gonzago.events.store import RUN_ID, LogError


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

    def endings(self) -> dict[str, str]:
        return dict(self._endings)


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
        if not RUN_ID.fullmatch(run_id):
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
        from gonzago.events.store import RunLog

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
