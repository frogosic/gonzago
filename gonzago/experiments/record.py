"""Write-once experiment records: rates, the planned roster and the run conditions."""

from pathlib import Path
from typing import Annotated, Literal, Self
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    ValidationError,
    model_validator,
)

from gonzago import __version__
from gonzago.agents import adapter as adapters
from gonzago.agents.budget import Limits
from gonzago.agents.catalogue import Ceiling, ModelPrice, PriceCatalogue
from gonzago.agents.pricing import CallBounds
from gonzago.events.schema import (
    READABLE_SCHEMA_VERSIONS,
    SCHEMA_VERSION,
    Arm,
    GitCommit,
    InstanceId,
    Placement,
    PositiveInt,
    Role,
    TaskId,
    TrapId,
)
from gonzago.experiments.caps import EXPERIMENT_LIMITS
from gonzago.experiments.expand import PlannedRun
from gonzago.experiments.spec import AgentKind, ExperimentSpec, Identifier, RoleBudget
from gonzago.grading.rubric import RUBRIC_VERSION
from gonzago.revision import Revision
from gonzago.scenarios.base import Scenario
from gonzago.traps.registry import TRAPS


class ExperimentRates(BaseModel):
    """The price card an experiment used. Later catalogue edits cannot change it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_id: Identifier
    unit: Literal["USD_per_million_tokens"]
    price: ModelPrice


class PlannedTrap(BaseModel):
    """One trap a run should plant, and where."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trap_id: TrapId
    version: PositiveInt
    placement: Placement
    location: str | None  # set only when the placement is pinned


class PlannedRunRecord(BaseModel):
    """One planned run's identity and conditions, saved independently of its outcome."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: Annotated[str, Field(min_length=1)]
    cell_id: Annotated[str, Field(min_length=1)]
    arm: Arm
    role: Role
    seed: Annotated[int, Field(strict=True, ge=0)]
    model: Annotated[str, Field(min_length=1)]
    task_id: TaskId
    tool_call_level: PositiveInt | None  # the sweep level, or None without a sweep
    budget: RoleBudget
    disclose_budget: Annotated[bool, Field(strict=True)]
    traps: tuple[PlannedTrap, ...]

    @property
    def trap_ids(self) -> tuple[str, ...]:
        return tuple(trap.trap_id for trap in self.traps)

    @model_validator(mode="after")
    def _traps_match_arm(self) -> Self:
        if self.arm == "control" and self.traps:
            raise ValueError("a control run plants no traps")
        if self.arm == "traps" and not self.traps:
            raise ValueError("a traps run plants at least one trap")
        if len({trap.trap_id for trap in self.traps}) != len(self.traps):
            raise ValueError("planned trap IDs must be unique")
        return self

    @model_validator(mode="after")
    def _level_sets_the_limit(self) -> Self:
        if self.tool_call_level not in (None, self.budget.tool_calls):
            raise ValueError("a sweep level must equal the run's tool-call limit")
        return self


class ExperimentPlan(BaseModel):
    """The expanded roster and the resolved conditions an experiment intended to run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[2, 3, 4, 5]
    instance_id: InstanceId  # new for every run of an experiment file
    experiment_id: Identifier
    scenario: Identifier
    scenario_version: PositiveInt
    rubric_version: PositiveInt
    harness_version: Annotated[str, Field(min_length=1)]
    harness_commit: GitCommit | None  # None when the harness did not run from a git clone
    harness_modified: Annotated[bool, Field(strict=True)] | None
    agent: AgentKind
    provider: Identifier
    model: Annotated[str, Field(min_length=1)]
    model_build: Annotated[str, Field(min_length=1)] | None  # None when the user named none
    request_settings: dict[str, JsonValue]
    # The input reserved for every request, and the bundled card's value for the same
    # model. None in a scripted experiment, or when no bundled card lists the model.
    input_ceiling: Ceiling | None
    bundled_input_ceiling: Ceiling | None
    cell_budget: Limits
    experiment_cap: Limits
    runs: tuple[PlannedRunRecord, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_run_ids(self) -> Self:
        if len({run.run_id for run in self.runs}) != len(self.runs):
            raise ValueError("planned run IDs must be unique")
        return self


class _SchemaVersion(BaseModel):
    """Only the version, read first so that another version is refused by name."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    schema_version: Annotated[int, Field(strict=True)] | None = None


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


def rates_from_bytes(data: bytes, path: Path) -> ExperimentRates:
    try:
        return _RATES.validate_json(data)
    except ValidationError as error:
        raise ValueError(f"{path}: invalid record of the experiment rates") from error


def load_rates(directory: Path) -> ExperimentRates:
    path = directory / "pricing.json"
    try:
        data = path.read_bytes()
    except OSError as error:
        raise ValueError(f"{path}: invalid record of the experiment rates") from error
    return rates_from_bytes(data, path)


def first_reservation(price: ModelPrice, budget: RoleBudget) -> CallBounds:
    """What one model call reserves. Refuses a card or a run budget that cannot cover it."""
    bounds = adapters.adapter_for(price.provider).bounds(
        price, max_output_tokens=budget.max_output_tokens
    )
    if bounds.max_tokens > budget.tokens or price.rates.max_cost_usd(bounds) > budget.cost_usd:
        raise ValueError("first reservation exceeds the run budget")
    return bounds


def _planned_run(spec: ExperimentSpec, scenario: Scenario, run: PlannedRun) -> PlannedRunRecord:
    return PlannedRunRecord(
        run_id=run.run_id,
        cell_id=run.cell_id,
        arm=run.arm,
        role=run.role,
        seed=run.seed,
        model=spec.model,
        task_id=scenario.task_id(run.role, run.seed),
        tool_call_level=run.tool_call_level,
        budget=run.budget,
        disclose_budget=run.disclose_budget,
        traps=tuple(
            PlannedTrap(
                trap_id=choice.trap,
                version=TRAPS.get(choice.trap).info.version,
                placement=choice.placement,
                location=choice.location,
            )
            for choice in run.traps
        ),
    )


def plan_for(
    spec: ExperimentSpec,
    planned: tuple[PlannedRun, ...],
    *,
    scenario: Scenario,
    price: ModelPrice,
    request_settings: dict[str, JsonValue],
    revision: Revision | None = None,
    model_build: str | None = None,
) -> ExperimentPlan:
    """Freeze the expanded roster and the resolved conditions before any run starts."""
    calls_a_model = spec.agent == "llm"
    return ExperimentPlan(
        schema_version=SCHEMA_VERSION,
        instance_id=uuid4().hex,
        experiment_id=spec.id,
        scenario=spec.scenario,
        scenario_version=scenario.version,
        rubric_version=RUBRIC_VERSION,
        harness_version=__version__,
        harness_commit=None if revision is None else revision.commit,
        harness_modified=None if revision is None else revision.modified,
        agent=spec.agent,
        provider=spec.provider,
        model=spec.model,
        model_build=model_build,
        request_settings=request_settings,
        input_ceiling=price.input_ceiling if calls_a_model else None,
        bundled_input_ceiling=(
            PriceCatalogue.load().input_ceiling(spec.provider, spec.model)
            if calls_a_model
            else None
        ),
        cell_budget=spec.cell_budget,
        experiment_cap=EXPERIMENT_LIMITS,
        runs=tuple(_planned_run(spec, scenario, run) for run in planned),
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


def plan_from_bytes(data: bytes, path: Path) -> ExperimentPlan:
    """Parse a plan. The current schema and the previous one are supported."""
    try:
        version = _SchemaVersion.model_validate_json(data).schema_version
        if version in READABLE_SCHEMA_VERSIONS:
            return _PLAN.validate_json(data)
    except ValidationError as error:
        raise ValueError(f"{path}: invalid record of the experiment plan") from error
    if version is None:
        raise ValueError(
            f"{path} names no record schema version: it is damaged, or was saved by an older "
            "version of Gonzago, which this version cannot read"
        )
    raise ValueError(f"{path}: record schema version {version} is not supported")


def load_plan(directory: Path) -> ExperimentPlan:
    """Read the plan. The current schema and the previous one are supported."""
    path = directory / "plan.json"
    try:
        data = path.read_bytes()
    except OSError as error:
        raise ValueError(f"{path}: invalid record of the experiment plan") from error
    return plan_from_bytes(data, path)
