"""One rule for every provider: a reply that reports an error is never acted on."""

from typing import cast

# A location in a reply: field names, "[]" for any list item, or "[kind]" for a list
# item whose type is "kind".
type Place = tuple[str, ...]

# Shared by the two chat-completions adapters. Some servers send arguments as an object.
CHAT_ARGUMENTS: Place = (
    "choices",
    "[]",
    "message",
    "tool_calls",
    "[]",
    "function",
    "arguments",
)

_ERROR_FIELDS = frozenset({"error", "errors", "is_error"})


def refuse_reported_error(data: object, *, except_at: tuple[Place, ...] = ()) -> None:
    """Raise if any part of a decoded reply reports an error.

    Provider SDKs keep or drop fields they do not declare, so the whole reply is
    searched, not only the documented places. Each adapter names the exact places
    that hold tool arguments or our own request. The provider's text is left out.
    """
    if isinstance(data, list):
        for item in cast(list[object], data):
            below = _below(except_at, "[]", f"[{_kind(item)}]")
            if () not in below:
                refuse_reported_error(item, except_at=below)
    elif isinstance(data, dict):
        for name, value in cast(dict[object, object], data).items():
            below = _below(except_at, name)
            if () in below:
                continue
            if name in _ERROR_FIELDS and value not in (None, False, "", []):
                raise ValueError("the model reply reports an error")
            refuse_reported_error(value, except_at=below)


def _kind(item: object) -> object:
    return cast(dict[object, object], item).get("type") if isinstance(item, dict) else None


def _below(places: tuple[Place, ...], *steps: object) -> tuple[Place, ...]:
    """What is left of each place after taking one of these steps."""
    return tuple(place[1:] for place in places if place and place[0] in steps)
