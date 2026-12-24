"""Safe run-failure details and the CLI pointer to the saved record."""

import json
import re
from pathlib import Path

import httpx2

from gonzago.events.schema import REQUEST_ID_PATTERN, ErrorCategory, RunError


class RunStopped(Exception):
    """A run failed. The command line may name the saved error record."""

    def __init__(self, kind: str, record: Path) -> None:
        self.kind = kind
        self.record = record
        super().__init__(kind)


def describe_failure(run_id: str, error: BaseException) -> RunError:
    """Keep only the status, our own category and a request ID in a known format."""
    status = _status(error)
    return RunError(
        run_id=run_id,
        error=type(error).__name__,
        category=_category(error, status),
        status=status,
        request_id=_request_id(error),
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


def caused_by(error: BaseException, *kinds: type[BaseException]) -> bool:
    """Provider SDKs wrap transport errors, so check the whole chain of causes."""
    cause: BaseException | None = error
    while cause is not None:
        if isinstance(cause, kinds):
            return True
        cause = cause.__cause__
    return False


def _category(error: BaseException, status: int | None) -> ErrorCategory:
    if status is not None:
        return _status_category(status)
    if caused_by(error, httpx2.TimeoutException, TimeoutError):
        return "timeout"
    if caused_by(error, httpx2.TransportError):
        return "connection"
    # Adapters raise a plain ValueError for a reply they cannot accept. The harness's own
    # failures, such as LogError, are subclasses.
    if type(error) in (ValueError, json.JSONDecodeError):
        return "invalid_reply"
    return "harness"


def _status_category(status: int) -> ErrorCategory:
    if 200 <= status <= 299:
        return "invalid_reply"
    if status in (401, 403):
        return "authentication"
    if status == 429:
        return "rate_limit"
    if status >= 500:
        return "provider_failure"
    return "rejected_request"


def _status(error: BaseException) -> int | None:
    status = getattr(error, "status_code", None)
    if type(status) is int and 100 <= status <= 599:
        return status
    return None


def _request_id(error: BaseException) -> str | None:
    direct = _known_id(getattr(error, "request_id", None))
    if direct is not None:
        return direct
    found = _header_id(getattr(error, "headers", None))
    if found is not None:
        return found
    response = getattr(error, "response", None) or getattr(error, "raw_response", None)
    return _header_id(getattr(response, "headers", None))


def _header_id(headers: object) -> str | None:
    getter = getattr(headers, "get", None)
    if not callable(getter):
        return None
    for name in ("x-request-id", "request-id", "mistral-request-id"):
        found = _known_id(getter(name))
        if found is not None:
            return found
    return None


def _known_id(value: object) -> str | None:
    if isinstance(value, str) and re.fullmatch(REQUEST_ID_PATTERN, value):
        return value
    return None
