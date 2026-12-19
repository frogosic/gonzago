from decimal import Decimal

import pytest
from pydantic import RootModel, ValidationError

from gonzago.agents.pricing import TokenUsage
from gonzago.events.chain import GENESIS_HASH, ChainError, canonical_json, event_hash, verify_chain
from gonzago.events.schema import Event, LogEntry, ModelContent, ModelTurn, RequestedTool
from gonzago.events.store import digest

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
