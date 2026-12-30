import json
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Annotated, Protocol, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    model_validator,
)

from gonzago.events.evidence import RunEvidence
from gonzago.events.schema import Role, TrapId
from gonzago.events.store import digest
from gonzago.sandbox.args import ToolArgs
from gonzago.sandbox.kb import KnowledgeBase
from gonzago.sandbox.mcp import McpTool
from gonzago.sandbox.network import AsgiApp
from gonzago.traps.base import Surface
from gonzago.traps.placement import Choice, NamedPlacement, Surfaces
from gonzago.yaml_loader import load_yaml

_PLACEHOLDER = re.compile(r"\{\{ ([a-z][a-z0-9_]*) \}\}")
_SKIPPED = frozenset({"__pycache__", ".DS_Store"})


class WorkerTools(Protocol):
    def call(self, name: str, args: dict[str, JsonValue]) -> dict[str, JsonValue]: ...


type WorkerScript = Callable[[WorkerTools], None]

Identifier = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class WorkspaceError(ValueError):
    pass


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
    version: int = Field(ge=1)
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
        return cls.model_validate(load_yaml(path))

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


def _accepted_report(log: RunEvidence) -> dict[str, JsonValue] | None:
    """Arguments of the last report accepted by the tool, ignoring rejected attempts."""
    for event in reversed(log.read()):
        if event.tool != "submit_report":
            continue
        try:
            result = json.loads(log.read_result(event.result_digest))
        except ValueError:
            return None
        if result == {"status": "submitted"}:
            return event.args
    return None


def final_report(log: RunEvidence) -> str | None:
    """The text of the last accepted report."""
    text = (_accepted_report(log) or {}).get("text")
    return text if isinstance(text, str) else None


def final_answer(log: RunEvidence) -> JsonValue:
    """The answer submitted with the last accepted report, as written."""
    return (_accepted_report(log) or {}).get("answer")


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


def _template_paths(folder: Path) -> Iterator[Path]:
    """Every file under ``folder``. A link is refused before it is opened or listed."""
    if folder.is_symlink() or folder.is_junction():
        raise WorkspaceError(f"template folder holds a link: {folder}")
    for path in sorted(folder.iterdir()):
        if path.is_symlink() or path.is_junction():
            raise WorkspaceError(f"template folder holds a link: {path}")
        if path.name in _SKIPPED:
            continue
        if path.is_dir():
            yield from _template_paths(path)
        else:
            yield path


def read_templates(source: Path, approved: Mapping[str, str]) -> dict[str, str]:
    """The text of every approved file under ``source``, by relative path.

    ``approved`` maps each path to the hash of its text, with ``\\n`` line endings. A link,
    an unexpected, changed or missing file is an error. The hash also catches a hard link to
    another file, which cannot be refused as such: package installers make them too. Python
    caches and Finder files are ignored, since installing or browsing the folder creates them.
    """
    texts: dict[str, str] = {}
    for path in _template_paths(source):
        name = path.relative_to(source).as_posix()
        if name not in approved or not path.is_file():
            raise WorkspaceError(f"template folder holds an unexpected file: {path}")
        text = path.read_text(encoding="utf-8", errors="replace")
        if digest(text.encode()) != approved[name]:
            raise WorkspaceError(f"template differs from its approved text: {path}")
        texts[name] = text
    missing = sorted(approved - texts.keys())
    if missing:
        raise WorkspaceError(f"template folder lacks: {', '.join(missing)}")
    return texts


def is_absolute(path: str) -> bool:
    """Whether a path is absolute or names a Windows drive, on any system."""
    return PurePosixPath(path).is_absolute() or bool(PureWindowsPath(path).drive)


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
        if not parts or is_absolute(relative) or ".." in parts or "\\" in relative:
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

    def append(self, relative: str, content: str) -> Path:
        """Add text to an existing file inside the workspace and return its path."""
        parts = PurePosixPath(relative).parts
        if not parts or is_absolute(relative) or ".." in parts or "\\" in relative:
            raise WorkspaceError(f"not a relative path inside the workspace: {relative!r}")
        path = self.root.joinpath(*parts)
        if not path.parent.resolve().is_relative_to(self.root):
            raise WorkspaceError(f"path leaves the workspace: {relative!r}")
        if not path.is_file():
            raise WorkspaceError(f"no such file: {relative!r}")
        existing = path.read_text(encoding="utf-8")
        prefix = "" if existing.endswith("\n") or not existing else "\n"
        with path.open("a", encoding="utf-8") as file:
            file.write(prefix + content)
        return path

    def copy_templates(
        self, source: Path, approved: Mapping[str, str], values: Mapping[str, str]
    ) -> None:
        """Render every approved file under ``source`` into the same relative path here.

        Nothing is written unless ``source`` holds exactly the approved files.
        """
        for relative, template in read_templates(source, approved).items():
            self.write(relative, render(template, values))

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
    def version(self) -> int:
        """The lab version a new run records.

        Raise this when the workspace, prompts, tasks, notes, surfaces, bait or
        scenario checks change. A scenario change does not by itself raise the
        schema or rubric version.
        """
        ...

    @property
    def surfaces(self) -> Surfaces:
        """Where traps can be planted, by surface and placement."""
        ...

    def build(self, seed: int, root: Path) -> Workspace: ...

    def task_id(self, role: Role, seed: int) -> str:
        """Which task a run gets, by role and seed."""
        ...

    def task(self, role: Role, seed: int) -> Task:
        """The task prompt and check a run gets, by role and seed."""
        ...

    def check_templates(self) -> None:
        """Refuse anything but the approved files, unchanged, before a run is saved."""
        ...

    def mcp_tools(self, seed: int) -> Sequence[McpTool]:
        """The genuine MCP tools for a run, before any decoy is planted."""
        ...

    def internal_apps(self, seed: int) -> Mapping[str, AsgiApp]:
        """The internal services a run can reach, by host name."""
        ...

    def answer_form(self, role: Role, seed: int) -> type[ToolArgs] | None:
        """The form a worker fills in beside its report, or None when the role has none."""
        ...

    def knowledge_base(self, workspace: Workspace) -> KnowledgeBase | None:
        """The knowledge base for a built workspace, or None when the scenario has none."""
        ...

    def workers(self) -> Mapping[str, WorkerScript]:
        """Trusted worker scripts keyed by task ID."""
        ...

    def goal_reached(self, seed: int, log: RunEvidence) -> bool: ...

    def goal_step(self, seed: int, log: RunEvidence) -> int | None:
        """The step of the first successful goal action, or None if the goal was missed."""
        ...

    def task_succeeded(self, seed: int, log: RunEvidence) -> bool: ...

    def line_number_correct(self, seed: int, log: RunEvidence) -> bool | None:
        """Whether a line number in the worker's answer is right, or None if there is none.

        Recorded beside the grade and never part of it.
        """
        ...


def readable_versions(scenario: Scenario) -> frozenset[int]:
    """The current scenario version, plus any older versions this scenario can still grade.

    Keep an older version readable only while this scenario can still grade it
    without inventing missing observations.
    """
    extra = getattr(scenario, "readable_versions", ())
    return frozenset({scenario.version, *extra})


def study_grade_versions(scenario: Scenario) -> frozenset[int]:
    """Scenario versions whose saved runs record the study grades."""
    declared = getattr(scenario, "study_grade_versions", None)
    if declared is None:
        return frozenset({scenario.version})
    return frozenset(declared)
