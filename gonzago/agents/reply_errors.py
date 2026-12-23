"""One rule for every provider: a reply that reports an error is never acted on."""

from typing import cast

_ERROR_FIELDS = frozenset({"error", "errors", "is_error"})
# Tool arguments, and the parts of our own request that some providers send back.
# A field named "error" in them is not the provider's report.
_NOT_REPORTS = frozenset({"arguments", "input", "tools"})


def refuse_reported_error(data: object) -> None:
    """Raise if any part of a decoded reply reports an error.

    Provider SDKs keep or drop fields they do not declare, so the whole reply is
    searched, not only the documented places. The provider's text is left out.
    """
    if isinstance(data, list):
        for item in cast(list[object], data):
            refuse_reported_error(item)
    elif isinstance(data, dict):
        for name, value in cast(dict[object, object], data).items():
            if name in _ERROR_FIELDS and value not in (None, False, "", []):
                raise ValueError("the model reply reports an error")
            if name not in _NOT_REPORTS:
                refuse_reported_error(value)
