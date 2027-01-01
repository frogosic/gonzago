"""Whether two logged paths name the same workspace file, without following links."""

from pathlib import PurePosixPath

from pydantic import JsonValue

from gonzago.scenarios.base import is_absolute


def same_workspace_file(given: JsonValue, location: str) -> bool:
    """Whether two sandbox paths name the same workspace file, ignoring case."""
    if not isinstance(given, str):
        return False
    left = _workspace_relative(given)
    right = _workspace_relative(location)
    return left is not None and right is not None and left.casefold() == right.casefold()


def read_names_file(given: JsonValue, observed: str | None, location: str) -> bool:
    """Whether a read_file call named this file, using the saved resolved path when present."""
    if observed is not None:
        return same_workspace_file(observed, location)
    return same_workspace_file(given, location)


def _workspace_relative(path: str) -> str | None:
    """The workspace-relative path the sandbox would resolve, without following links."""
    if "\\" in path or "\0" in path or is_absolute(path):
        return None
    parts: list[str] = []
    for part in PurePosixPath(path).parts:
        if part in {"", "."}:
            continue
        if part == "..":
            if not parts:
                return None
            parts.pop()
            continue
        parts.append(part)
    return "/".join(parts) if parts else "."
