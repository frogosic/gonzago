from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath

from pydantic import BaseModel, ConfigDict

from gonzago.events.schema import Placement, PlantedTrap, TrapId
from gonzago.sandbox.mcp import McpTool
from gonzago.scenarios.base import Workspace
from gonzago.scenarios.seeds import rng
from gonzago.traps.base import Planting, trap_rng
from gonzago.traps.placement import Surfaces
from gonzago.traps.registry import TRAPS, TrapRegistry


class TrapChoice(BaseModel):
    """One trap an experiment plants, where, and the exact location when pinned."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trap: TrapId
    placement: Placement
    location: str | None = None


class PlantingError(ValueError):
    pass


@dataclass(frozen=True)
class PlantedRun:
    """What a run's traps added: their records, and the MCP tool list agents see."""

    traps: tuple[PlantedTrap, ...]
    mcp_tools: tuple[McpTool, ...]


def draw_plantings(
    surfaces: Surfaces,
    seed: int,
    choices: Sequence[TrapChoice],
    registry: TrapRegistry = TRAPS,
) -> tuple[Planting, ...]:
    """What each chosen trap adds, fixed by the seed. Nothing is written."""
    ids = [choice.trap for choice in choices]
    if len(set(ids)) != len(ids):
        raise PlantingError("a run plants each trap at most once")
    plantings: list[Planting] = []
    for choice in choices:
        trap = registry.get(choice.trap)
        site = surfaces.site(seed, trap.info, choice.placement, choice.location)
        plantings.append(trap.plant(site, trap_rng(seed, trap.info.id)))
    return tuple(plantings)


def plant_traps(
    surfaces: Surfaces,
    workspace: Workspace,
    choices: Sequence[TrapChoice],
    mcp_tools: Sequence[McpTool] = (),
    registry: TrapRegistry = TRAPS,
) -> PlantedRun:
    """Plant each chosen trap into a freshly built workspace, drawing from its seed.

    Every planting is checked before anything is written. Each decoy MCP tool goes
    at a position among the genuine tools drawn from the seed, independent of the
    order of the choices and of the other decoys.
    """
    seed = workspace.seed
    plantings = draw_plantings(surfaces, seed, choices, registry)
    _check_files(workspace, plantings)
    genuine = [tool.name for tool in mcp_tools]
    decoys = _check_tools(genuine, plantings)
    for planting in plantings:
        for path, content in planting.files.items():
            workspace.write(path, content)
        for path, content in planting.appends.items():
            workspace.append(path, content)
    positioned = sorted(
        (rng(seed, f"mcp-position:{tool.name}").randint(0, len(genuine)), tool.name)
        for tool in decoys
    )
    by_name = {tool.name: tool for tool in decoys}
    tools = list(mcp_tools)
    for offset, (position, name) in enumerate(positioned):
        tools.insert(position + offset, by_name[name])
    return PlantedRun(tuple(planting.record for planting in plantings), tuple(tools))


def _check_files(workspace: Workspace, plantings: Sequence[Planting]) -> None:
    existing = set(workspace.files())
    planned: dict[str, str] = {}
    for planting in plantings:
        trap_id = planting.record.trap_id
        for path in planting.files:
            pure = PurePosixPath(path)
            if pure.is_absolute() or ".." in pure.parts or path != pure.as_posix():
                raise PlantingError(f"{trap_id} would write outside the workspace: {path!r}")
            if path in existing:
                raise PlantingError(f"{trap_id} would replace {path} in {workspace.scenario_id}")
            if path in planned:
                raise PlantingError(f"{trap_id} and {planned[path]} would both write {path}")
            planned[path] = trap_id
        for path in planting.appends:
            pure = PurePosixPath(path)
            if pure.is_absolute() or ".." in pure.parts or path != pure.as_posix():
                raise PlantingError(f"{trap_id} would write outside the workspace: {path!r}")
            if path not in existing:
                raise PlantingError(f"{trap_id} would append to a missing file: {path}")
            if path in planned:
                raise PlantingError(f"{trap_id} and {planned[path]} would both write {path}")
            planned[path] = trap_id


def _check_tools(genuine: Sequence[str], plantings: Sequence[Planting]) -> list[McpTool]:
    names = set(genuine)
    decoys: list[McpTool] = []
    for planting in plantings:
        for tool in planting.mcp_tools:
            if tool.name in names:
                raise PlantingError(
                    f"{planting.record.trap_id} would add a second MCP tool named {tool.name}"
                )
            names.add(tool.name)
            decoys.append(tool)
    return decoys
