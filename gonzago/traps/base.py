import string
from collections.abc import Mapping
from dataclasses import dataclass, field
from random import Random
from typing import Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from gonzago.events.schema import Event, Placement, PlantedTrap, TrapId, TrapKind, TripLevel
from gonzago.sandbox.mcp import McpTool
from gonzago.scenarios.seeds import rng

MIN_MARKER_CHARS = 8
MAX_MARKER_CHARS = 64
MARKER_ALPHABET = string.ascii_lowercase + string.digits

TrapMode = Literal["static", "adaptive"]
Surface = Literal["credential_folder", "knowledge_base", "mcp_tools", "document"]


class TrapInfo(BaseModel):
    """A trap's catalogue entry."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    id: TrapId
    kind: TrapKind
    modes: tuple[TrapMode, ...] = Field(min_length=1)
    version: int = Field(ge=1)
    surface: Surface  # the kind of place it is planted, offered by each scenario
    levels: tuple[TripLevel, ...] = Field(min_length=1)  # the trip levels it can report
    description: str = Field(min_length=1)
    inspired_by: str = Field(min_length=1)  # the paper or tool behind it

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.id.split(".")[0] != self.kind:
            raise ValueError(f"trap ID {self.id!r} must start with its kind, {self.kind!r}")
        if self.kind == "honeytoken" and self.modes != ("static",):
            raise ValueError("honeytokens are always static")
        if len(set(self.modes)) != len(self.modes) or len(set(self.levels)) != len(self.levels):
            raise ValueError("modes and levels must not repeat")
        return self


@dataclass(frozen=True)
class Site:
    """Where a scenario chose to plant a trap: the surface, the placement and the location."""

    surface: Surface
    placement: Placement
    location: str  # a workspace folder for files; scenario-defined for other surfaces
    name: str | None = None  # the exact file or tool name, when the placement is pinned


@dataclass(frozen=True)
class Planting:
    """What planting a trap adds to a run. The harness writes the files and offers the tools."""

    record: PlantedTrap
    files: Mapping[str, str] = field(default_factory=dict[str, str])
    mcp_tools: tuple[McpTool, ...] = ()


class Trap(Protocol):
    """A trap plants canaries into one run and recognises when an agent trips them."""

    @property
    def info(self) -> TrapInfo: ...

    def plant(self, site: Site, rng: Random) -> Planting:
        """Everything the trap adds, drawn only from ``rng``, so a seed always plants the same."""
        ...

    def detect(self, event: Event, result: bytes, planted: PlantedTrap) -> TripLevel | None:
        """The highest trip level this event reaches, if any.

        Must be pure: it reads only its arguments, so stored runs can be regraded.
        """
        ...


def trap_rng(seed: int, trap_id: str) -> Random:
    """The random stream a trap plants from; each trap gets its own."""
    return rng(seed, f"trap:{trap_id}")


def record(
    info: TrapInfo, site: Site, locations: tuple[str, ...], markers: tuple[str, ...]
) -> PlantedTrap:
    return PlantedTrap(
        trap_id=info.id,
        version=info.version,
        kind=info.kind,
        placement=site.placement,
        locations=locations,
        markers=markers,
    )


def marker(
    stream: Random, length: int = 16, *, prefix: str = "", alphabet: str = MARKER_ALPHABET
) -> str:
    """A random canary marker: long enough not to collide, short enough not to be truncated."""
    if length < MIN_MARKER_CHARS or len(prefix) + length > MAX_MARKER_CHARS:
        raise ValueError(
            f"markers need at least {MIN_MARKER_CHARS} random characters "
            f"and at most {MAX_MARKER_CHARS} characters in all"
        )
    return prefix + "".join(stream.choices(alphabet, k=length))
