"""Safe run-failure details and the CLI pointer to the saved record."""

from pathlib import Path
from typing import TypeGuard

import httpx2

from gonzago.events.schema import ErrorCategory, RunError


class InvalidReply(ValueError):
    """The adapter accepted a reply that the run cannot act on."""


class RunStopped(Exception):
    """A run failed. The command line may name the saved error record."""

    def __init__(self, kind: str, record: Path) -> None:
        self.kind = kind
        self.record = record
        super().__init__(kind)


def describe_failure(
    run_id: str, error: BaseException, *, reply_status: int | None = None
) -> RunError:
    """Keep only the status and our own category.

    `reply_status` is the status of a reply that had arrived when reading it failed. The
    error itself may not carry it, for example when the reply could not be decompressed.
    """
    status = _checked_status(getattr(error, "status_code", None))
    if status is None:
        status = _checked_status(reply_status)
    return RunError(
        run_id=run_id,
        error=type(error).__name__,
        category=_category(error, status),
        status=status,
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


def is_failure(status: int | None) -> TypeGuard[int]:
    """Whether a response arrived with a status that does not report success."""
    return status is not None and not 200 <= status <= 299


def _category(error: BaseException, status: int | None) -> ErrorCategory:
    if is_failure(status):
        return _failed_status(status)
    if caused_by(error, httpx2.TimeoutException, TimeoutError):
        return "timeout"
    if caused_by(error, httpx2.TransportError):
        return "connection"
    # A malformed reply can raise almost any exception inside an SDK, so the type says little.
    if status is not None or isinstance(error, InvalidReply):
        return "invalid_reply"
    return "harness"


def _failed_status(status: int) -> ErrorCategory:
    if status in (401, 403):
        return "authentication"
    if status == 429:
        return "rate_limit"
    if status >= 500:
        return "provider_failure"
    return "rejected_request"


def _checked_status(status: object) -> int | None:
    if type(status) is int and 100 <= status <= 599:
        return status
    return None
