"""Sanitized run-failure details and the CLI pointer to the saved record."""

import json
from pathlib import Path
from typing import cast

from gonzago.events.schema import RunError

_MESSAGE_LIMIT = 200
_ID_LIMIT = 200


class RunStopped(Exception):
    """A run failed. The command line may name the saved error record."""

    def __init__(self, kind: str, record: Path) -> None:
        self.kind = kind
        self.record = record
        super().__init__(kind)


def describe_failure(run_id: str, error: BaseException) -> RunError:
    """Keep status, request id, provider type or code, and a short message."""
    return RunError(
        run_id=run_id,
        error=type(error).__name__,
        status=_status(error),
        request_id=_request_id(error),
        code=_code(error),
        type=_provider_type(error),
        message=_message(error),
    )


def error_records(root: Path) -> frozenset[Path]:
    """Return the error records already saved under an experiment directory."""
    if not root.is_dir():
        return frozenset()
    return frozenset(path for path in root.glob("*/error.json") if path.is_file())


def failure_record(root: Path, *, before: frozenset[Path] | None = None) -> Path | None:
    """Return an error record written after `before`, if one exists."""
    matches = sorted(error_records(root) - (before or frozenset()))
    if not matches:
        return None
    return matches[0]


def stopped_run(
    root: Path, error: BaseException, *, before: frozenset[Path] | None = None
) -> BaseException:
    """Point at an error record written by the current invocation."""
    record = failure_record(root, before=before)
    if record is None:
        return error
    return RunStopped(type(error).__name__, record)


def _status(error: BaseException) -> int | None:
    status = getattr(error, "status_code", None)
    if type(status) is int and 100 <= status <= 599:
        return status
    return None


def _request_id(error: BaseException) -> str | None:
    direct = _short_id(getattr(error, "request_id", None))
    if direct is not None:
        return direct
    headers = getattr(error, "headers", None)
    found = _header_id(headers)
    if found is not None:
        return found
    response = getattr(error, "response", None) or getattr(error, "raw_response", None)
    return _header_id(getattr(response, "headers", None))


def _header_id(headers: object) -> str | None:
    getter = getattr(headers, "get", None)
    if not callable(getter):
        return None
    for name in ("x-request-id", "request-id", "mistral-request-id"):
        found = _short_id(getter(name))
        if found is not None:
            return found
    return None


def _code(error: BaseException) -> str | None:
    for name in ("code", "error_code"):
        found = _short_text(getattr(error, name, None))
        if found is not None:
            return found
    body = _body_map(getattr(error, "body", None))
    if body is None:
        return None
    return _short_text(body.get("code"))


def _provider_type(error: BaseException) -> str | None:
    found = _short_text(getattr(error, "type", None))
    if found is not None:
        return found
    body = _body_map(getattr(error, "body", None))
    if body is None:
        return None
    return _short_text(body.get("type"))


def _message(error: BaseException) -> str | None:
    api_message = _short_text(getattr(error, "api_message", None))
    if api_message is not None:
        return api_message
    extracted = _message_from_body(getattr(error, "body", None))
    if extracted is not None:
        return extracted
    if _provider_error(error):
        return None
    message = getattr(error, "message", None)
    if isinstance(message, str):
        return _short_text(message)
    return _short_text(str(error))


def _provider_error(error: BaseException) -> bool:
    body = getattr(error, "body", None)
    status = getattr(error, "status_code", None)
    return body is not None or status is not None


def _message_from_body(body: object) -> str | None:
    mapped = _body_map(body)
    if mapped is None:
        return None
    nested = _body_map(mapped.get("error"))
    if nested is not None:
        found = _short_text(nested.get("message"))
        if found is not None:
            return found
    return _short_text(mapped.get("message"))


def _body_map(body: object) -> dict[str, object] | None:
    if isinstance(body, dict):
        typed: dict[str, object] = {}
        items = cast(dict[object, object], body)
        for key, value in items.items():
            if isinstance(key, str):
                typed[key] = value
        return typed
    if isinstance(body, str):
        try:
            parsed: object = json.loads(body)
        except json.JSONDecodeError:
            return None
        return _body_map(parsed)
    return None


def _short_id(value: object) -> str | None:
    text = _short_text(value)
    if text is None or " " in text:
        return None
    return text[:_ID_LIMIT]


def _short_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = " ".join("".join(ch for ch in value if ch.isprintable()).split())
    if not cleaned:
        return None
    return cleaned[:_MESSAGE_LIMIT]
