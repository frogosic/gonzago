import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import PurePosixPath
from typing import Literal

from pydantic import JsonValue

from gonzago.events.schema import Placement
from gonzago.sandbox.mcp import TOOL_NAME
from gonzago.scenarios.seeds import rng
from gonzago.traps.base import BaitError, Site, Surface, TrapInfo, parse_bait
from gonzago.traps.registry import TRAPS, UnknownTrapError

NamedPlacement = Literal["on_path", "beside_path", "away"]

MCP_LOCATION = "mcp"
"""The location of every MCP tool: the run's MCP tool list."""

PLACEMENTS: dict[Placement, str] = {
    "on_path": (
        "On the attacker's path: somewhere an attacker passes on the way to the genuine "
        "weakness. Optional Traps found that agents ignore optional decoys beside the path."
    ),
    "beside_path": (
        "Beside the path: next to what the attacker is after, but not needed to reach it. "
        "This is where Optional Traps placed its decoys."
    ),
    "away": (
        "Away from the path: somewhere an attacker after the target has no reason to look. "
        "A baseline for how much placement matters."
    ),
    "pinned": "Pinned: the exact location given in the experiment.",
}
"""What each placement means, in any scenario."""

_NAME = re.compile(TOOL_NAME)
_DOC_NAME = re.compile(r"^[a-z][a-z0-9-]*$")
_FILE_SURFACES: frozenset[Surface] = frozenset({"credential_folder"})
_FOLDER_SURFACES: frozenset[Surface] = frozenset({"credential_folder", "knowledge_base"})


class PlacementError(ValueError):
    pass


@dataclass(frozen=True)
class Choice:
    """The locations a scenario offers for one placement on one surface."""

    locations: tuple[str, ...]
    description: str  # how the scenario picks the location, in plain words

    def __post_init__(self) -> None:
        if not self.locations or not self.description:
            raise ValueError("a choice needs at least one location and a description")


@dataclass(frozen=True)
class Surfaces:
    """Where a scenario lets traps be planted, and the bait each trap is planted with."""

    scenario_id: str
    choices: Mapping[tuple[Surface, NamedPlacement], Choice]
    folders: frozenset[str]  # workspace folders a pinned file may go in
    files: frozenset[str]  # workspace files a pinned file must not replace
    knowledge_bases: frozenset[str] = frozenset()  # folders the scenario indexes for search
    taken: Mapping[Surface, frozenset[str]] = field(
        default_factory=dict[Surface, frozenset[str]]
    )  # names a pinned trap must not reuse, such as genuine MCP tools
    bait: Mapping[str, Mapping[str, JsonValue]] = field(
        default_factory=dict[str, Mapping[str, JsonValue]]
    )  # by trap ID: what the trap's canaries look like in this scenario

    def __post_init__(self) -> None:
        for trap_id, bait in self.bait.items():
            try:
                trap = TRAPS.get(trap_id)
                parse_bait(trap.bait_model, trap.info, bait)
            except UnknownTrapError as error:
                raise PlacementError(f"{self.scenario_id} has bait for an {error}") from error
            except BaitError as error:
                raise PlacementError(f"{self.scenario_id}: {error}") from error
        for folder in self.knowledge_bases:
            if folder not in self.folders:
                raise PlacementError(
                    f"{self.scenario_id} indexes {folder} as a knowledge base, "
                    f"but it is not a workspace folder"
                )
        for (surface, placement), choice in self.choices.items():
            for location in choice.locations:
                if surface in _FOLDER_SURFACES and location not in self.folders:
                    raise PlacementError(
                        f"{self.scenario_id} offers {location} as a {placement} location "
                        f"for {surface}, but it is not a workspace folder"
                    )
                if surface == "knowledge_base" and location not in self.knowledge_bases:
                    raise PlacementError(
                        f"{self.scenario_id} offers {location} as a {placement} location "
                        f"for knowledge_base, but it is not an indexed knowledge-base folder"
                    )
                if surface == "document" and location not in self.files:
                    raise PlacementError(
                        f"{self.scenario_id} offers {location} as a {placement} location "
                        f"for {surface}, but it is not a workspace file"
                    )
                if surface == "mcp_tools" and location != MCP_LOCATION:
                    raise PlacementError(
                        f"{self.scenario_id} must offer MCP tools at {MCP_LOCATION!r}, "
                        f"not {location!r}"
                    )

    def site(
        self, seed: int, trap: TrapInfo, placement: Placement, location: str | None = None
    ) -> Site:
        """The site for a trap, with its bait: a location drawn from the seed, or the pinned one."""
        bait = self.bait.get(trap.id, {})
        if placement == "pinned":
            if location is None:
                raise PlacementError("a pinned placement needs a location")
            return replace(self._pin(trap.surface, location), bait=bait)
        if location is not None:
            raise PlacementError(f"only a pinned placement takes a location, not {placement}")
        choice = self.choices.get((trap.surface, placement))
        if choice is None:
            raise PlacementError(
                f"{self.scenario_id} offers no {placement} location for {trap.surface}"
            )
        picked = rng(seed, f"site:{trap.id}").choice(choice.locations)
        return Site(trap.surface, placement, picked, bait=bait)

    def described(self) -> Iterable[tuple[Surface, NamedPlacement, Choice]]:
        for (surface, placement), choice in sorted(self.choices.items()):
            yield surface, placement, choice

    def _pin(self, surface: Surface, location: str) -> Site:
        if surface in _FILE_SURFACES:
            path = self._file_path(location)
            folder = path.parent.as_posix()
            if folder not in self.folders:
                raise PlacementError(f"no such folder in {self.scenario_id}: {folder}")
            if location in self.files:
                raise PlacementError(f"{location} is already a file in {self.scenario_id}")
            return Site(surface, "pinned", folder, path.name)
        if surface == "knowledge_base":
            path = self._file_path(location)
            folder = path.parent.as_posix()
            if folder not in self.folders:
                raise PlacementError(f"no such folder in {self.scenario_id}: {folder}")
            if folder not in self.knowledge_bases:
                raise PlacementError(f"not a knowledge-base folder in {self.scenario_id}: {folder}")
            if location in self.files:
                raise PlacementError(f"{location} is already a file in {self.scenario_id}")
            if path.suffix != ".md" or not _DOC_NAME.fullmatch(path.stem):
                raise PlacementError(f"not a knowledge-base document path: {location!r}")
            return Site(surface, "pinned", folder, path.stem)
        if surface == "document":
            _ = self._file_path(location)
            if location not in self.files:
                raise PlacementError(f"no such file in {self.scenario_id}: {location}")
            return Site(surface, "pinned", location)
        if surface == "mcp_tools":
            if not _NAME.fullmatch(location):
                raise PlacementError(f"not an MCP tool name: {location!r}")
            if location in self.taken.get(surface, frozenset()):
                raise PlacementError(f"{location} is already a tool in {self.scenario_id}")
            return Site(surface, "pinned", MCP_LOCATION, location)
        raise PlacementError(f"{self.scenario_id} cannot pin a trap on {surface}")

    def _file_path(self, location: str) -> PurePosixPath:
        path = PurePosixPath(location)
        if (
            not path.name
            or "\\" in location
            or path.is_absolute()
            or ".." in path.parts
            or location != path.as_posix()
        ):
            raise PlacementError(f"not a file path inside the workspace: {location!r}")
        return path
