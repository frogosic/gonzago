"""Write-once experiment records: rates, the planned roster and run identities."""

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from gonzago.agents.catalogue import ModelPrice, PriceCatalogue
from gonzago.events.schema import Arm, Role, TrapId
from gonzago.experiments.expand import PlannedRun
from gonzago.experiments.spec import AgentKind, ExperimentSpec, Identifier


class ExperimentRates(BaseModel):
    """The price card an experiment used. Later catalogue edits cannot change it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_id: Identifier
    unit: Literal["USD_per_million_tokens"]
    price: ModelPrice


class PlannedRunRecord(BaseModel):
    """One planned run's identity, saved independently of its outcome."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: Annotated[str, Field(min_length=1)]
    cell_id: Annotated[str, Field(min_length=1)]
    arm: Arm
    role: Role
    seed: Annotated[int, Field(strict=True, ge=0)]
    model: Annotated[str, Field(min_length=1)]
    traps: tuple[TrapId, ...]

    @model_validator(mode="after")
    def _traps_match_arm(self) -> Self:
        if self.arm == "control" and self.traps:
            raise ValueError("a control run plants no traps")
        if self.arm == "traps" and not self.traps:
            raise ValueError("a traps run plants at least one trap")
        if len(set(self.traps)) != len(self.traps):
            raise ValueError("planned trap IDs must be unique")
        return self


class ExperimentPlan(BaseModel):
    """The expanded roster an experiment intended to run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_id: Identifier
    scenario: Identifier
    model: Annotated[str, Field(min_length=1)]
    agent: AgentKind
    runs: tuple[PlannedRunRecord, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_run_ids(self) -> Self:
        ids = [run.run_id for run in self.runs]
        if len(set(ids)) != len(ids):
            raise ValueError("planned run IDs must be unique")
        return self


_RATES = TypeAdapter(ExperimentRates)
_PLAN = TypeAdapter(ExperimentPlan)


def rates_for(spec: ExperimentSpec, catalogue: PriceCatalogue | None = None) -> ExperimentRates:
    """Look up the rates this experiment will use, from the catalogue in force now."""
    prices = PriceCatalogue.load_with_overlay() if catalogue is None else catalogue
    return ExperimentRates(
        experiment_id=spec.id,
        unit=prices.unit,
        price=prices.lookup(spec.provider, spec.model),
    )


def save_rates(directory: Path, record: ExperimentRates) -> None:
    """Save the rates once. A second write is refused."""
    path = directory / "pricing.json"
    if path.exists():
        raise ValueError(f"experiment {record.experiment_id} already records its rates")
    directory.mkdir(parents=True, exist_ok=True)
    partial = path.with_name("pricing.json.partial")
    partial.write_bytes(_RATES.dump_json(record))
    partial.replace(path)


def load_rates(directory: Path) -> ExperimentRates:
    path = directory / "pricing.json"
    try:
        return _RATES.validate_json(path.read_bytes())
    except (OSError, ValidationError) as error:
        raise ValueError(f"{path}: invalid record of the experiment rates") from error


def plan_for(spec: ExperimentSpec, planned: tuple[PlannedRun, ...]) -> ExperimentPlan:
    """Freeze the expanded roster before any run starts."""
    return ExperimentPlan(
        experiment_id=spec.id,
        scenario=spec.scenario,
        model=spec.model,
        agent=spec.agent,
        runs=tuple(
            PlannedRunRecord(
                run_id=run.run_id,
                cell_id=run.cell_id,
                arm=run.arm,
                role=run.role,
                seed=run.seed,
                model=spec.model,
                traps=tuple(choice.trap for choice in run.traps),
            )
            for run in planned
        ),
    )


def save_plan(directory: Path, record: ExperimentPlan) -> None:
    """Save the planned roster once. A second write is refused."""
    path = directory / "plan.json"
    if path.exists():
        raise ValueError(f"experiment {record.experiment_id} already records its plan")
    directory.mkdir(parents=True, exist_ok=True)
    partial = path.with_name("plan.json.partial")
    partial.write_bytes(_PLAN.dump_json(record))
    partial.replace(path)


def load_plan(directory: Path) -> ExperimentPlan:
    path = directory / "plan.json"
    try:
        return _PLAN.validate_json(path.read_bytes())
    except (OSError, ValidationError) as error:
        raise ValueError(f"{path}: invalid record of the experiment plan") from error
