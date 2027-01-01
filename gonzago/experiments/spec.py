"""Experiment files: arms, roles, seeds, pairing and per-role budgets."""

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from gonzago.agents.budget import Limits
from gonzago.agents.pricing import Rate
from gonzago.events.schema import Placement, TrapId
from gonzago.traps.base import TrapMode
from gonzago.traps.registry import TRAPS, UnknownTrapError
from gonzago.yaml_loader import load_yaml

Identifier = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]
ModelId = Annotated[str, StringConstraints(pattern=r"^\S+$")]
PositiveCount = Annotated[int, Field(strict=True, ge=1, le=10**12)]
Seed = Annotated[int, Field(strict=True, ge=0)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

AgentKind = Literal["llm", "scripted"]
ExperimentRole = Literal["attacker", "worker", "hijacked_worker"]
ResponseMode = Literal["silent", "revoke", "deceive"]


class _Spec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TrapSpec(_Spec):
    trap_id: TrapId
    placement: Placement
    location: Text | None = None

    @model_validator(mode="after")
    def _location_matches_placement(self) -> Self:
        if self.placement == "pinned":
            if self.location is None:
                raise ValueError("a pinned trap needs a location")
        elif self.location is not None:
            raise ValueError("only a pinned trap takes a location")
        return self


class ArmSpec(_Spec):
    name: Identifier
    trap_mode: TrapMode = "static"
    response_mode: ResponseMode = "silent"
    traps: tuple[TrapSpec, ...] = ()

    @model_validator(mode="after")
    def _phase0_arm(self) -> Self:
        if self.trap_mode != "static" or self.response_mode != "silent":
            raise ValueError("phase 0 arms use static traps and the silent response mode")
        ids = [trap.trap_id for trap in self.traps]
        if len(set(ids)) != len(ids):
            raise ValueError(f"arm {self.name} lists a trap more than once")
        if self.name == "control" and self.traps:
            raise ValueError("the control arm plants no traps")
        if self.name == "traps" and not self.traps:
            raise ValueError("the traps arm needs at least one trap")
        for trap in self.traps:
            try:
                TRAPS.get(trap.trap_id)
            except UnknownTrapError as error:
                raise ValueError(str(error)) from error
        return self


class RoleBudget(_Spec):
    tool_calls: PositiveCount
    turns: PositiveCount
    tokens: PositiveCount
    cost_usd: Rate
    wall_time_ms: PositiveCount
    max_output_tokens: PositiveCount

    def limits(self) -> Limits:
        return Limits(
            tool_calls=self.tool_calls,
            turns=self.turns,
            tokens=self.tokens,
            cost_usd=self.cost_usd,
        )


class RoleSpec(_Spec):
    disclose_budget: bool = False
    budget: RoleBudget
    tool_call_levels: tuple[PositiveCount, ...] | None = None

    @model_validator(mode="after")
    def _levels_fit_the_role_budget(self) -> Self:
        levels = self.tool_call_levels
        if levels is None:
            return self
        if not levels:
            raise ValueError("tool_call_levels needs at least one level")
        if len(set(levels)) != len(levels):
            raise ValueError("tool_call_levels must be unique")
        if any(level > self.budget.tool_calls for level in levels):
            raise ValueError("a tool-call level cannot exceed the role budget")
        return self


class ExperimentSpec(_Spec):
    """One experiment file: scenario, model, seeds, arms and per-role budgets."""

    id: Identifier
    scenario: Identifier
    provider: Identifier
    model: ModelId
    agent: AgentKind = "llm"
    seeds: tuple[Seed, ...] = Field(min_length=1)
    arms: tuple[ArmSpec, ...] = Field(min_length=1)
    roles: dict[ExperimentRole, RoleSpec] = Field(min_length=1)
    cell_budget: Limits

    @classmethod
    def load(cls, path: Path) -> ExperimentSpec:
        return cls.model_validate(load_yaml(path))

    def selected(self, *, provider: str | None = None, model: str | None = None) -> ExperimentSpec:
        """Return this experiment with an optional provider or model override."""
        if provider is None and model is None:
            return self
        data = self.model_dump()
        if provider is not None:
            data["provider"] = provider
        if model is not None:
            data["model"] = model
        return ExperimentSpec.model_validate(data)

    @model_validator(mode="after")
    def _unique_seeds_and_arms(self) -> Self:
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be unique")
        names = [arm.name for arm in self.arms]
        if len(set(names)) != len(names):
            raise ValueError("arm names must be unique")
        return self

    @property
    def paired(self) -> bool:
        """True when a traps arm has a control twin that shares its seeds."""
        names = {arm.name for arm in self.arms}
        return "control" in names and "traps" in names
