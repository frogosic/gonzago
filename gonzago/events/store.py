"""Append-only run logs, stored results, and parsing of the saved run records."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import RootModel, TypeAdapter, ValidationError

from gonzago.events.chain import event_hash, verify_chain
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

if TYPE_CHECKING:
    from gonzago.events.index import EventIndex

RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
_PLANTED = TypeAdapter(tuple[PlantedTrap, ...])
_CONTEXT = TypeAdapter(RunContext)
_RUN = TypeAdapter(RunRecord)
_ERROR = TypeAdapter(RunError)


class LogError(ValueError):
    pass


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_content(data: bytes) -> ModelContent:
    try:
        return ModelContent.model_validate_json(data)
    except ValidationError as error:
        raise LogError("invalid model content") from error


def read_required(path: Path, missing: str) -> bytes:
    if not path.exists():
        raise LogError(missing)
    try:
        return path.read_bytes()
    except OSError as error:
        raise LogError(missing) from error


def parse_context(data: bytes, path: Path, run_id: str) -> RunContext:
    try:
        context = _CONTEXT.validate_json(data)
    except ValidationError as error:
        raise LogError(f"{path}: invalid record of the run context") from error
    if context.run_id != run_id:
        raise LogError(f"{path}: run_id {context.run_id!r} does not match {run_id!r}")
    return context


def parse_planted(data: bytes, path: Path) -> tuple[PlantedTrap, ...]:
    try:
        return _PLANTED.validate_json(data)
    except ValidationError as error:
        raise LogError(f"{path}: invalid record of planted traps") from error


def parse_ending(data: bytes, path: Path, run_id: str) -> RunRecord:
    try:
        ending = _RUN.validate_json(data)
    except ValidationError as error:
        raise LogError(f"{path}: invalid record of the run ending") from error
    if ending.run_id != run_id:
        raise LogError(f"{path}: run_id {ending.run_id!r} does not match {run_id!r}")
    return ending


def parse_error(data: bytes, path: Path, run_id: str) -> RunError:
    try:
        record = _ERROR.validate_json(data)
    except ValidationError as error:
        raise LogError(f"{path}: invalid record of the run error") from error
    if record.run_id != run_id:
        raise LogError(f"{path}: run_id {record.run_id!r} does not match {run_id!r}")
    return record


class RunLog:
    """Append-only log with tool results and model replies stored by digest.

    Assumes a single writer per run: the head and next step are cached after the
    first read, so a second writer on the same run would fork the chain.
    """

    def __init__(self, root: Path, run_id: str, index: EventIndex | None = None) -> None:
        if not RUN_ID.fullmatch(run_id):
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
            parse_content(result)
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
        return parse_content(self.read_result(turn.result_digest))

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
                parse_content(data)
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
