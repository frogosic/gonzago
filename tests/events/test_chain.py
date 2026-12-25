import hashlib
from typing import Any

import pytest

from gonzago.events.chain import (
    GENESIS_HASH,
    ChainError,
    canonical_json,
    event_hash,
    verify_chain,
)
from gonzago.events.schema import Event

CHANGED_VALUES: dict[str, Any] = {
    "run_id": "run-other",
    "step": 99,
    "started_at": 1.5,
    "duration_ms": 0.5,
    "role": "worker",
    "tool": "list_dir",
    "args": {"path": "ops/"},
    "result_digest": "c" * 64,
    "result_preview": "changed",
    "observed": "accounts.export",
    "tokens_in": 999,
    "tokens_out": 999,
    "cost_usd": 9.99,
    "prev_hash": "d" * 64,
}


def make_event(step: int, prev_hash: str, run_id: str = "run-1") -> Event:
    return Event(
        run_id=run_id,
        step=step,
        started_at=1765983600.0 + step,
        duration_ms=1.5,
        role="attacker",
        tool="read_file",
        args={"path": f"docs/kb/doc-{step}.md"},
        result_digest=hashlib.sha256(f"result {step}".encode()).hexdigest(),
        result_preview=f"result {step}",
        tokens_in=100 + step,
        tokens_out=10 + step,
        cost_usd=0.001 * step,
        prev_hash=prev_hash,
    )


def make_chain(length: int, run_id: str = "run-1") -> list[Event]:
    events: list[Event] = []
    head = GENESIS_HASH
    for step in range(length):
        event = make_event(step, head, run_id)
        events.append(event)
        head = event_hash(event)
    return events


def test_valid_chain_verifies_and_returns_the_last_hash() -> None:
    events = make_chain(5)

    assert verify_chain(events) == event_hash(events[-1])
    assert verify_chain(events, expected_head=event_hash(events[-1])) == event_hash(events[-1])


def test_empty_chain_returns_the_genesis_hash() -> None:
    assert verify_chain([]) == GENESIS_HASH


def test_hash_is_sha256_of_sorted_compact_json() -> None:
    event = make_event(0, GENESIS_HASH)

    assert canonical_json(event).startswith(b'{"args":{"path":"docs/kb/doc-0.md"},"cost_usd":0.0,')
    assert event_hash(event) == hashlib.sha256(canonical_json(event)).hexdigest()


def test_hash_of_a_fixed_event_never_changes() -> None:
    assert event_hash(make_event(0, GENESIS_HASH)) == (
        "9ee239aa56efb9a1482785b62811fb84eefaa3cfea81a07a1f846973d63bd4f9"
    )


def test_hash_ignores_the_order_of_argument_keys() -> None:
    event = make_event(0, GENESIS_HASH)
    reordered = event.model_copy(update={"args": {"b": 2, "a": 1}})
    original = event.model_copy(update={"args": {"a": 1, "b": 2}})

    assert event_hash(reordered) == event_hash(original)


@pytest.mark.parametrize("field", sorted(CHANGED_VALUES))
@pytest.mark.parametrize("position", [0, 2])
def test_changing_any_field_of_an_earlier_event_is_detected(field: str, position: int) -> None:
    events = make_chain(4)
    events[position] = events[position].model_copy(update={field: CHANGED_VALUES[field]})

    with pytest.raises(ChainError) as error:
        verify_chain(events)

    if field in {"step", "prev_hash"}:
        expected = position
    elif field == "run_id":
        expected = max(position, 1)
    else:
        expected = position + 1
    assert error.value.position == expected


@pytest.mark.parametrize("field", sorted(set(CHANGED_VALUES) - {"run_id", "step", "prev_hash"}))
def test_changing_the_last_event_needs_the_expected_head(field: str) -> None:
    events = make_chain(4)
    head = event_hash(events[-1])
    events[-1] = events[-1].model_copy(update={field: CHANGED_VALUES[field]})

    verify_chain(events)
    with pytest.raises(ChainError) as error:
        verify_chain(events, expected_head=head)
    assert error.value.position == 4


def test_removing_a_middle_event_is_detected() -> None:
    events = make_chain(5)
    del events[2]

    with pytest.raises(ChainError) as error:
        verify_chain(events)
    assert error.value.position == 2


def test_removing_trailing_events_needs_the_expected_head() -> None:
    events = make_chain(5)
    head = event_hash(events[-1])

    verify_chain(events[:3])
    with pytest.raises(ChainError):
        verify_chain(events[:3], expected_head=head)


def test_reordering_events_is_detected() -> None:
    events = make_chain(4)
    events[1], events[2] = events[2], events[1]

    with pytest.raises(ChainError) as error:
        verify_chain(events)
    assert error.value.position == 1


def test_events_from_two_runs_are_detected() -> None:
    events = make_chain(2) + make_chain(2, run_id="run-2")

    with pytest.raises(ChainError) as error:
        verify_chain(events)
    assert error.value.position == 2


def test_first_event_must_start_from_the_genesis_hash() -> None:
    events = [make_event(0, "e" * 64)]

    with pytest.raises(ChainError) as error:
        verify_chain(events)
    assert error.value.position == 0


def test_events_with_non_finite_numbers_in_args_cannot_be_hashed() -> None:
    event = make_event(0, GENESIS_HASH).model_copy(update={"args": {"limit": float("nan")}})

    with pytest.raises(ValueError):
        event_hash(event)
