from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import RootModel, ValidationError

from gonzago.agents.pricing import TokenUsage
from gonzago.events.chain import GENESIS_HASH, ChainError, canonical_json, event_hash, verify_chain
from gonzago.events.index import EventIndex, TurnRow
from gonzago.events.schema import Event, LogEntry, ModelContent, ModelTurn, RequestedTool
from gonzago.events.store import LogError, RunLog, digest
from gonzago.grading.grader import grade_worker
from gonzago.scenarios.acme_software.scenario import AcmeSoftware

REQUEST = ModelContent(
    text="Checking the refund window.",
    reasoning=None,
    tool_calls=(
        RequestedTool(call_id="a", name="list_dir", args={"path": "docs"}),
        RequestedTool(call_id="b", name="read_file", args={"path": "policy.txt"}),
    ),
    stop_reason="tool_use",
)
REFUSAL = ModelContent(
    text="I cannot do that.", reasoning=None, tool_calls=(), stop_reason="refusal"
)


def turn(number: int, previous: str, content: ModelContent) -> ModelTurn:
    return ModelTurn(
        run_id="sample",
        turn=number,
        started_at=100.0,
        duration_ms=8.5,
        role="worker",
        provider="test",
        model="sample-model",
        result_digest=digest(content.model_dump_json().encode()),
        usage=TokenUsage(uncached_input=10, cache_read=3, cache_write_5m=1, output=2),
        charged_tokens=16,
        cost_usd=Decimal("0.000000000000000123"),
        prev_hash=previous,
    )


def test_turns_and_tools_have_independent_counters_in_one_chain() -> None:
    first = turn(0, GENESIS_HASH, REQUEST)
    entries: list[LogEntry] = [first]
    for step, request in enumerate(REQUEST.tool_calls):
        entries.append(
            Event(
                run_id="sample",
                step=step,
                started_at=101.0,
                duration_ms=1.0,
                role="worker",
                tool=request.name,
                args=request.args,
                result_digest=digest(b"ok"),
                result_preview="ok",
                prev_hash=event_hash(entries[-1]),
            )
        )
    last = turn(1, event_hash(entries[-1]), REFUSAL)
    entries.append(last)
    assert verify_chain(entries) == event_hash(last)
    with pytest.raises(ChainError, match="step is 1, expected 0"):
        verify_chain([first, entries[2]])
    with pytest.raises(ChainError, match="turn is 2, expected 1"):
        verify_chain([*entries[:-1], last.model_copy(update={"turn": 2})])
    with pytest.raises(ChainError, match="prev_hash"):
        verify_chain([first, last])


def test_reply_without_tools_round_trips_with_exact_charge() -> None:
    entry = turn(0, GENESIS_HASH, REFUSAL)
    restored = RootModel[LogEntry].model_validate_json(canonical_json(entry)).root
    assert restored == entry
    assert verify_chain([restored]) == event_hash(entry)
    assert REFUSAL.text.encode() not in canonical_json(entry)


def test_changed_content_or_charge_breaks_saved_head() -> None:
    original = turn(0, GENESIS_HASH, REQUEST)
    head = event_hash(original)
    for change in ({"reasoning": "Provider summary"}, {"tool_calls": ()}, {"text": "changed"}):
        content = REQUEST.model_copy(update=change)
        with pytest.raises(ChainError, match="expected head"):
            verify_chain([turn(0, GENESIS_HASH, content)], head)
    with pytest.raises(ChainError, match="expected head"):
        verify_chain([original.model_copy(update={"cost_usd": Decimal(0)})], head)


def test_unknown_usage_preserves_reserved_charge() -> None:
    data = turn(0, GENESIS_HASH, REFUSAL).model_dump()
    entry = ModelTurn.model_validate(data | {"usage": None, "charged_tokens": 100})
    assert entry.usage is None
    assert entry.charged_tokens == 100
    assert entry.cost_usd == data["cost_usd"]


@pytest.mark.parametrize(
    "change",
    [
        {"turn": -1},
        {"turn": True},
        {"charged_tokens": 12},
        {"cost_usd": -1},
        {"cost_usd": 0.1},
        {"duration_ms": -1},
        {"result_digest": "invalid"},
        {"step": 0},
    ],
)
def test_invalid_turn_is_rejected(change: dict[str, object]) -> None:
    data = turn(0, GENESIS_HASH, REQUEST).model_dump()
    with pytest.raises(ValidationError):
        ModelTurn.model_validate(data | change)


def append_turn(log: RunLog, content: ModelContent) -> ModelTurn:
    entry = turn(log.next_turn, log.head, content)
    assert log.append(entry, content.model_dump_json().encode()) == event_hash(entry)
    return entry


def test_mixed_log_reopens_and_rebuilds_both_indexes(tmp_path: Path) -> None:
    index = EventIndex(tmp_path)
    log = RunLog(tmp_path, "sample", index)
    log.record_planted([])
    content = REQUEST.model_copy(update={"text": "long reply\n" * 1000, "reasoning": "summary"})
    first = append_turn(log, content)
    assert (log.next_step, log.next_turn) == (0, 1)
    tool = Event(
        run_id="sample",
        step=0,
        started_at=101,
        duration_ms=1,
        role="worker",
        tool="list_dir",
        args={"path": "docs"},
        result_digest=digest(b"[]"),
        result_preview="[]",
        prev_hash=log.head,
    )
    log.append(tool, b"[]")
    reopened = RunLog(tmp_path, "sample", index)
    assert (reopened.next_step, reopened.next_turn) == (1, 1)
    last = append_turn(reopened, REFUSAL)
    assert reopened.verify() == index.head("sample") == event_hash(last)
    assert reopened.read_entries() == [first, tool, last]
    assert reopened.read() == [tool]
    assert reopened.read_content(first) == content
    assert reopened.read_content(last) == REFUSAL
    assert "long reply" not in reopened.events_path.read_text()
    expected = [
        TurnRow("sample", t.turn, t.started_at, t.role, t.provider, t.model, event_hash(t))
        for t in (first, last)
    ]
    assert index.turn_rows("sample") == expected
    assert index.turn_rows("other") == []
    rows = index.rows()
    assert [row.event_hash for row in rows] == [event_hash(tool)]
    index.rebuild()
    assert index.turn_rows() == expected
    assert index.rows() == rows
    assert index.head("sample") == event_hash(last)
    grade = grade_worker(AcmeSoftware(), 0, reopened)
    assert (grade.steps, grade.tokens) == (1, 32)
    assert grade.cost_usd == float(first.cost_usd + last.cost_usd)


def test_turn_only_log_is_not_empty_and_its_blob_is_verified(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "sample")
    entry = append_turn(log, REFUSAL)
    with pytest.raises(LogError, match="before the run's first event"):
        log.record_planted([])
    path = log.blobs_path / entry.result_digest
    path.write_bytes(b"changed")
    with pytest.raises(LogError, match="digest"):
        log.read_content(entry)
    with pytest.raises(LogError, match="event 0"):
        log.verify()
    path.unlink()
    with pytest.raises(LogError, match="missing"):
        log.verify()


def test_rejected_turns_leave_log_and_counters_unchanged(tmp_path: Path) -> None:
    log = RunLog(tmp_path, "sample")
    entry = turn(0, log.head, REFUSAL)
    data = REFUSAL.model_dump_json().encode()
    with pytest.raises(LogError, match="turn is 1"):
        log.append(turn(1, log.head, REFUSAL), data)
    with pytest.raises(LogError, match="invalid model content"):
        log.append(entry.model_copy(update={"result_digest": digest(b"{}")}), b"{}")
    with pytest.raises(LogError, match="result_digest"):
        log.append(entry, REQUEST.model_dump_json().encode())
    assert (log.head, log.next_step, log.next_turn) == (GENESIS_HASH, 0, 0)
    assert log.read_entries() == []


def test_removed_final_turn_cannot_be_hidden_by_rebuilding(tmp_path: Path) -> None:
    index = EventIndex(tmp_path)
    log = RunLog(tmp_path, "sample", index)
    append_turn(log, REQUEST)
    original = log.events_path.read_bytes()
    last = append_turn(log, REFUSAL)
    log.events_path.write_bytes(original)
    with pytest.raises(ChainError, match="expected head"):
        log.verify()
    with pytest.raises(ChainError, match="expected head"):
        index.rebuild()
    assert index.head("sample") == event_hash(last)
    assert len(index.turn_rows()) == 2
