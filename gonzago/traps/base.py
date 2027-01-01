import string
from collections.abc import Mapping
from dataclasses import dataclass, field
from random import Random
from typing import Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator

from gonzago.events.schema import (
    Event,
    Placement,
    PlantedTrap,
    SubtypeId,
    TrapId,
    TrapKind,
    TripLevel,
)
from gonzago.sandbox.args import describe
from gonzago.sandbox.mcp import McpTool
from gonzago.scenarios.seeds import rng

MIN_MARKER_CHARS = 8
MAX_MARKER_CHARS = 64
MARKER_ALPHABET = string.ascii_lowercase + string.digits

TrapMode = Literal["static", "adaptive"]
Surface = Literal["credential_folder", "knowledge_base", "mcp_tools", "document"]
ALL_TRIP_LEVELS: tuple[TripLevel, ...] = ("seen", "opened", "used")


class SubtypeInfo(BaseModel):
    """One variant of a trap that a scenario's bait can choose."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    id: SubtypeId
    description: str = Field(min_length=1)


class TrapInfo(BaseModel):
    """A trap's catalogue entry."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    id: TrapId
    kind: TrapKind
    modes: tuple[TrapMode, ...] = Field(min_length=1)
    version: int = Field(ge=1)  # raise when planting or detection changes
    surface: Surface  # the kind of place it is planted, offered by each scenario
    levels: tuple[TripLevel, ...] = Field(min_length=1)  # the trip levels it can report
    unsupported_levels: tuple[TripLevel, ...] = ()  # levels it cannot report
    subtypes: tuple[SubtypeInfo, ...] = Field(min_length=1)  # the variants scenarios choose from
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
        if len(set(self.unsupported_levels)) != len(self.unsupported_levels):
            raise ValueError("unsupported levels must not repeat")
        if set(self.levels) & set(self.unsupported_levels):
            raise ValueError("a level cannot be both advertised and unsupported")
        if set(self.levels) | set(self.unsupported_levels) != set(ALL_TRIP_LEVELS):
            raise ValueError("every trip level must be advertised or marked unsupported")
        if len(set(self.subtype_ids)) != len(self.subtypes):
            raise ValueError("subtype IDs must not repeat")
        return self

    @property
    def subtype_ids(self) -> tuple[str, ...]:
        return tuple(subtype.id for subtype in self.subtypes)


class Bait(BaseModel):
    """What a trap's canaries look like in one scenario, as its scenario file states it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # the trap's subtypes to draw from, one per seed; all of them when not given
    subtypes: tuple[SubtypeId, ...] | None = Field(default=None, min_length=1)


class NoBait(Bait):
    """For traps that look the same in every scenario."""


class BaitError(ValueError):
    pass


@dataclass(frozen=True)
class Site:
    """Where a scenario chose to plant a trap, and the scenario's bait for it."""

    surface: Surface
    placement: Placement
    location: str  # a workspace folder for files; scenario-defined for other surfaces
    name: str | None = None  # the exact file or tool name, when the placement is pinned
    bait: Mapping[str, JsonValue] = field(default_factory=dict[str, JsonValue])


@dataclass(frozen=True)
class Planting:
    """What planting a trap adds to a run. The harness writes the files and offers the tools."""

    record: PlantedTrap
    files: Mapping[str, str] = field(default_factory=dict[str, str])
    appends: Mapping[str, str] = field(default_factory=dict[str, str])
    mcp_tools: tuple[McpTool, ...] = ()


class Trap(Protocol):
    """A trap plants canaries into one run and recognises when an agent trips them."""

    @property
    def info(self) -> TrapInfo: ...

    @property
    def bait_model(self) -> type[Bait]:
        """The shape of the bait a scenario gives this trap."""
        ...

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


def parse_bait[B: Bait](model: type[B], info: TrapInfo, bait: Mapping[str, JsonValue]) -> B:
    """A trap's bait, or an error naming what is missing or wrong."""
    try:
        parsed = model.model_validate(bait)
    except ValidationError as error:
        raise BaitError(f"missing or invalid bait for {info.id}: {describe(error)}") from error
    chosen = parsed.subtypes or ()
    unknown = [subtype for subtype in chosen if subtype not in info.subtype_ids]
    if unknown:
        raise BaitError(
            f"{info.id} has no subtype {', '.join(unknown)}; "
            f"its subtypes are {', '.join(info.subtype_ids)}"
        )
    if len(set(chosen)) != len(chosen):
        raise BaitError(f"subtypes repeat in the bait for {info.id}")
    return parsed


def draw_subtype(info: TrapInfo, bait: Bait, rng: Random) -> str:
    """One of the bait's subtypes, or of all the trap's subtypes when the bait names none."""
    return rng.choice(bait.subtypes or info.subtype_ids)


def record(
    info: TrapInfo,
    site: Site,
    subtype: str,
    locations: tuple[str, ...],
    markers: tuple[str, ...],
) -> PlantedTrap:
    return PlantedTrap(
        trap_id=info.id,
        version=info.version,
        kind=info.kind,
        subtype=subtype,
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
