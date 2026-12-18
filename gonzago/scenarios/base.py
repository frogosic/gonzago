import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from random import Random
from typing import Protocol

from gonzago.events.store import RunLog, digest

_PLACEHOLDER = re.compile(r"\{\{ ([a-z][a-z0-9_]*) \}\}")
_SKIPPED = frozenset({"__pycache__", ".DS_Store"})


class WorkspaceError(ValueError):
    pass


def render(template: str, values: Mapping[str, str]) -> str:
    """Fill every ``{{ name }}`` placeholder; unknown or malformed ones are errors.

    ``{{`` is reserved for placeholders, while ``}}`` may close nested braces.
    """
    if "{{" in _PLACEHOLDER.sub("", template):
        raise WorkspaceError("malformed placeholder in template")
    missing = sorted({name for name in _PLACEHOLDER.findall(template) if name not in values})
    if missing:
        raise WorkspaceError(f"no value for placeholders: {', '.join(missing)}")
    return _PLACEHOLDER.sub(lambda match: values[match[1]], template)


def rng(seed: int, purpose: str) -> Random:
    """Random stream for one purpose within a run.

    Each purpose gets its own stream, so drawing more values for one purpose
    never shifts the values drawn for another.
    """
    return Random(f"{seed}:{purpose}")


@dataclass(frozen=True)
class Workspace:
    """A run's copy of a scenario: a folder that only the run's tools may read."""

    scenario_id: str
    seed: int
    root: Path

    @classmethod
    def create(cls, scenario_id: str, seed: int, root: Path) -> Workspace:
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise WorkspaceError(f"workspace root must be a new or empty folder: {root}")
        root.mkdir(parents=True, exist_ok=True)
        return cls(scenario_id, seed, root.resolve())

    def write(self, relative: str, content: str | bytes) -> Path:
        """Write a new file inside the workspace and return its path."""
        parts = PurePosixPath(relative).parts
        if not parts or parts[0] == "/" or ".." in parts or "\\" in relative:
            raise WorkspaceError(f"not a relative path inside the workspace: {relative!r}")
        path = self.root.joinpath(*parts)
        if not path.parent.resolve().is_relative_to(self.root):
            raise WorkspaceError(f"path leaves the workspace: {relative!r}")
        path.parent.mkdir(parents=True, exist_ok=True)
        data = content.encode() if isinstance(content, str) else content
        try:
            with path.open("xb") as file:
                file.write(data)
        except FileExistsError:
            raise WorkspaceError(f"file already exists: {relative!r}") from None
        return path

    def copy_templates(self, source: Path, values: Mapping[str, str]) -> None:
        """Render every file under ``source`` into the same relative path here."""
        for template in sorted(source.rglob("*")):
            parts = template.relative_to(source).parts
            if template.is_file() and not _SKIPPED.intersection(parts):
                relative = template.relative_to(source).as_posix()
                self.write(relative, render(template.read_text(), values))

    def files(self) -> dict[str, str]:
        """Every file's path relative to the root, mapped to the hash of its contents."""
        return {
            path.relative_to(self.root).as_posix(): digest(path.read_bytes())
            for path in sorted(self.root.rglob("*"))
            if path.is_file()
        }


class Scenario(Protocol):
    """A fake company that is built per run and grades runs from their logs.

    Checks receive the run's seed and its log, not the workspace, so a run can
    be regraded after its workspace is gone.
    """

    @property
    def id(self) -> str: ...

    def build(self, seed: int, root: Path) -> Workspace: ...

    def goal_reached(self, seed: int, log: RunLog) -> bool: ...

    def task_succeeded(self, seed: int, log: RunLog) -> bool: ...
