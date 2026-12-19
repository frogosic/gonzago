import hashlib
import json
from collections.abc import Sequence

from gonzago.events.schema import LogEntry, ModelTurn

GENESIS_HASH = "0" * 64


class ChainError(ValueError):
    def __init__(self, position: int, reason: str) -> None:
        super().__init__(f"event {position}: {reason}")
        self.position = position
        self.reason = reason


def canonical_json(event: LogEntry) -> bytes:
    return json.dumps(
        event.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()


def event_hash(event: LogEntry) -> str:
    return hashlib.sha256(canonical_json(event)).hexdigest()


def verify_chain(events: Sequence[LogEntry], expected_head: str | None = None) -> str:
    """Check one run's events in order and return the hash of the last one.

    The chain alone cannot detect a change to the last event or removed trailing
    events; pass ``expected_head`` from an independent record to detect those.
    """
    head = GENESIS_HASH
    step = turn = 0
    for position, event in enumerate(events):
        if event.run_id != events[0].run_id:
            raise ChainError(position, f"run_id {event.run_id!r} differs from {events[0].run_id!r}")
        if isinstance(event, ModelTurn):
            if event.turn != turn:
                raise ChainError(position, f"turn is {event.turn}, expected {turn}")
            turn += 1
        else:
            if event.step != step:
                raise ChainError(position, f"step is {event.step}, expected {step}")
            step += 1
        if event.prev_hash != head:
            raise ChainError(position, "prev_hash does not match the previous event")
        head = event_hash(event)
    if expected_head is not None and head != expected_head:
        raise ChainError(len(events), "last event hash does not match the expected head")
    return head
