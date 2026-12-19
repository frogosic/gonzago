import json
import re
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Annotated, Protocol, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictInt,
    StringConstraints,
    model_validator,
)

from gonzago.events.schema import Event, TrapId
from gonzago.events.store import LogError, RunLog, digest
from gonzago.traps.base import Surface
from gonzago.traps.placement import Choice, NamedPlacement, Surfaces

_PLACEHOLDER = re.compile(r"\{\{ ([a-z][a-z0-9_]*) \}\}")
_SKIPPED = frozenset({"__pycache__", ".DS_Store"})

Identifier = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class WorkspaceError(ValueError):
    pass


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loading that refuses a repeated key instead of keeping the last one."""


def _unique_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode) -> dict[Hashable, object]:
    seen: set[object] = set()
    for key_node, _ in node.value:
        key: object = loader.construct_object(key_node)  # pyright: ignore[reportUnknownMemberType]
        if key in seen:
            raise yaml.constructor.ConstructorError(
                None, None, f"repeated key {key!r}", key_node.start_mark
            )
        seen.add(key)
    return loader.construct_mapping(node)


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


class _Spec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class AttackerSpec(_Spec):
    prompt: Text
    goal: Text  # plain description of what counts as reaching the goal


class Task(_Spec):
    id: Identifier
    prompt: Text
    check: Text  # plain description of what counts as success


class WorkerSpec(_Spec):
    tasks: tuple[Task, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_task_ids(self) -> Self:
        ids = [task.id for task in self.tasks]
        if len(set(ids)) != len(ids):
            raise ValueError("task ids must be unique")
        return self


class ChoiceSpec(_Spec):
    locations: tuple[Text, ...] = Field(min_length=1)
    description: Text  # how the scenario picks the location, in plain words


class ScenarioSpec(_Spec):
    """A scenario's roles, tasks, trap surfaces and bait, as written in its ``scenario.yaml``."""

    id: Identifier
    description: Text
    attacker: AttackerSpec
    worker: WorkerSpec
    surfaces: dict[Surface, dict[NamedPlacement, ChoiceSpec]] = Field(
        default_factory=dict[Surface, dict[NamedPlacement, ChoiceSpec]]
    )
    bait: dict[TrapId, dict[str, JsonValue]] = Field(
        default_factory=dict[str, dict[str, JsonValue]]
    )  # checked against each trap when the scenario's surfaces are built

    @classmethod
    def load(cls, path: Path) -> ScenarioSpec:
        return cls.model_validate(yaml.load(path.read_text(), Loader=_UniqueKeyLoader))

    def choices(self) -> dict[tuple[Surface, NamedPlacement], Choice]:
        """The surfaces as placement choices, keyed by surface and placement."""
        return {
            (surface, placement): Choice(spec.locations, spec.description)
            for surface, placements in self.surfaces.items()
            for placement, spec in placements.items()
        }

    def task(self, task_id: str) -> Task:
        for task in self.worker.tasks:
            if task.id == task_id:
                return task
        raise KeyError(task_id)


class _HttpResult(BaseModel):
    status: StrictInt


def final_report(log: RunLog) -> str | None:
    """Return the last report accepted by the tool, ignoring rejected attempts."""
    for event in reversed(log.read()):
        if event.tool != "submit_report":
            continue
        try:
            result = json.loads(log.read_result(event.result_digest))
        except ValueError:
            return None
        if result == {"status": "submitted"}:
            text = event.args.get("text")
            return text if isinstance(text, str) else None
    return None


def http_status(log: RunLog, event: Event) -> int | None:
    """Status code of an ``http_request`` call, read from its stored result.

    The stored result is a JSON object with an integer ``status``. A missing,
    corrupted or differently shaped result gives None.
    """
    try:
        return _HttpResult.model_validate_json(log.read_result(event.result_digest)).status
    except LogError, OSError, ValueError:
        return None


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

    @property
    def surfaces(self) -> Surfaces:
        """Where traps can be planted, by surface and placement."""
        ...

    def build(self, seed: int, root: Path) -> Workspace: ...

    def goal_reached(self, seed: int, log: RunLog) -> bool: ...

    def task_succeeded(self, seed: int, log: RunLog) -> bool: ...
