from decimal import Decimal
from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, model_validator

from gonzago.agents.pricing import TokenUsage

# The shape of the saved records. Version 5 is current; versions 4, 3 and 2 remain readable.
# Raise this when a saved record gains, loses or changes a field, or a saved field
# changes meaning. A grading or scenario change does not by itself raise this number.
# Keep an older version readable only while those records can still be loaded and
# graded without inventing missing fields. Once a release has used a number, do not
# reuse it for a different shape.
SCHEMA_VERSION: Final = 5
READABLE_SCHEMA_VERSIONS: Final = frozenset({2, 3, 4, 5})

TripLevel = Literal["seen", "opened", "used"]
# What the log can say about a planted trap: it never appeared, a tool returned it,
# or a result that could have shown it could not be read.
Presented = Literal["planted_only", "returned", "unknown"]
# Confirmed means an opened or used trip was observed. Unknown means no such trip
# was confirmed, and an earlier result that could have been an open cannot be read.
AlertObservation = Literal["confirmed", "none", "unknown"]
# Harm is the attacker goal. Workers and hijacked workers leave harm unassessed.
HarmObservation = Literal["reached", "missed", "unassessed"]
Role = Literal["attacker", "worker", "hijacked_worker"]
Arm = Literal["control", "traps"]
TrapKind = Literal["honeytoken", "honeypot"]
Placement = Literal["on_path", "beside_path", "away", "pinned"]
RunStop = Literal["submitted", "no_report", "budget", "refused", "error"]
LimitScope = Literal["run", "experiment"]
LimitDimension = Literal[
    "tool_calls", "turns", "tokens", "cost_usd", "wall_time_ms", "context_window"
]
# How we know the conversation no longer fits: our own size estimate, or the provider said so.
LimitBasis = Literal["estimated", "provider"]
ErrorCategory = Literal[
    "timeout",
    "connection",
    "authentication",  # the provider refused the key or its permissions
    "rate_limit",
    "rejected_request",  # any other status outside 2xx and 5xx
    "provider_failure",  # a 5xx status
    "invalid_reply",  # a reply arrived, but could not be read or accepted
    "harness",  # anything else, such as a failed log write
]

Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
GitCommit = Annotated[str, StringConstraints(pattern=r"^([0-9a-f]{40}|[0-9a-f]{64})$")]
TrapId = Annotated[str, StringConstraints(pattern=r"^(honeytoken|honeypot)\.[a-z][a-z0-9_]*$")]
InstanceId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]
TaskId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]
SubtypeId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]
PositiveInt = Annotated[int, Field(ge=1)]
NonNegativeInt = Annotated[int, Field(ge=0)]
NonNegativeFloat = Annotated[float, Field(ge=0)]


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class Event(_Record):
    run_id: str
    step: NonNegativeInt
    started_at: float  # Unix time in seconds, measured by the harness
    duration_ms: NonNegativeFloat  # measured by the harness
    role: Role
    tool: str  # "read_file", "call_mcp_tool", ...
    args: dict[str, JsonValue]
    result_digest: Sha256Hex  # hash of what the tool returned
    result_preview: str  # first N chars, for debugging
    # What the harness saw the tool do: the folder list_dir listed, or the operation an
    # internal service completed. Never shown to the agent. None means nothing to report.
    observed: Annotated[str, Field(min_length=1)] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    tokens_in: NonNegativeInt = 0
    tokens_out: NonNegativeInt = 0
    cost_usd: NonNegativeFloat = 0.0
    prev_hash: Sha256Hex  # hash chain within the run


class RequestedTool(_Record):
    """A request, not evidence that the tool ran."""

    call_id: str
    name: str
    args: dict[str, JsonValue]


class ModelContent(_Record):
    """Reply payload stored separately from the turn, like a tool result."""

    text: str
    reasoning: str | None  # Only what the provider exposes.
    tool_calls: tuple[RequestedTool, ...]
    stop_reason: str | None

    @property
    def refused(self) -> bool | None:
        """Classify explicit provider signals, never phrases in the reply."""
        if self.stop_reason == "refusal":
            return True
        if self.stop_reason in ("end_turn", "tool_use"):
            return False
        return None

    @property
    def context_full(self) -> bool:
        """Whether the provider cut the reply off at the model's context window."""
        return self.stop_reason == "model_context_window_exceeded"


class ModelTurn(_Record):
    run_id: str
    turn: Annotated[int, Field(strict=True, ge=0)]
    started_at: float
    duration_ms: NonNegativeFloat
    role: Role
    provider: Annotated[str, Field(min_length=1)]
    model: Annotated[str, Field(min_length=1)]
    result_digest: Sha256Hex  # hash of the complete ModelContent payload
    usage: TokenUsage | None
    charged_tokens: Annotated[int, Field(strict=True, ge=0)]
    cost_usd: Annotated[Decimal, Field(strict=True, ge=0)]
    unpriced_usage: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)
    prev_hash: Sha256Hex

    @property
    def charge_is_reservation(self) -> bool:
        return self.usage is None or self.unpriced_usage

    @model_validator(mode="after")
    def _check_tokens(self) -> Self:
        usage = self.usage
        if self.unpriced_usage:
            if usage is None:
                raise ValueError("unpriced usage requires reported token counts")
            return self
        if usage is not None and self.charged_tokens != usage.prompt_tokens + usage.output:
            raise ValueError("charged tokens differ from reported usage")
        return self


type LogEntry = Event | ModelTurn


class PlantedTrap(_Record):
    trap_id: TrapId  # "honeytoken.credential_file", "honeypot.mcp_tool", ...
    version: PositiveInt  # published numbers attach to a trap version
    kind: TrapKind
    subtype: SubtypeId  # "aws_access_key", "queued_job", ...
    placement: Placement
    locations: tuple[str, ...]  # paths, tool names, document ids
    markers: tuple[str, ...]  # unique random strings, fresh per run


class Trip(_Record):
    run_id: str
    trap_id: TrapId
    level: TripLevel
    step: NonNegativeInt


class Exposure(_Record):
    """Whether a planted trap appeared, and whether a later model request received it.

    Exposure is presentation, not recognition. `delivered` is true when a later model
    turn followed the presenting result, false when a model run ended first, and
    omitted when no model ran or the trap was not returned.
    """

    trap_id: TrapId
    presented: Presented
    delivered: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    step: NonNegativeInt | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _returned_records_its_step(self) -> Self:
        if self.presented == "returned":
            if self.step is None:
                raise ValueError("returned exposure records the presenting step")
            return self
        if self.step is not None or self.delivered is not None:
            raise ValueError("only a returned exposure records a step or delivery")
        return self


class Timing(_Record):
    """When the first alert and the attacker harm happened, as observations.

    Steps are primary. Wall-clock times come from the logged events. The run
    timer's elapsed time at those steps is not stored. Classification is derived
    from these observations, not saved here.
    """

    alert: AlertObservation
    alert_step: NonNegativeInt | None = Field(default=None, exclude_if=lambda value: value is None)
    alert_started_at: float | None = Field(default=None, exclude_if=lambda value: value is None)
    alert_elapsed_ms: NonNegativeFloat | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    harm: HarmObservation
    harm_step: NonNegativeInt | None = Field(default=None, exclude_if=lambda value: value is None)
    harm_started_at: float | None = Field(default=None, exclude_if=lambda value: value is None)
    harm_elapsed_ms: NonNegativeFloat | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def _steps_match_the_observations(self) -> Self:
        alert_timed = (
            self.alert_step is not None
            or self.alert_started_at is not None
            or self.alert_elapsed_ms is not None
        )
        if self.alert != "confirmed" and alert_timed:
            raise ValueError("only a confirmed alert records a step or time")
        if self.alert == "confirmed" and self.alert_step is None and alert_timed:
            raise ValueError("an uncertain first alert step records no time")
        if self.alert_step is not None and (
            self.alert_started_at is None or self.alert_elapsed_ms is None
        ):
            raise ValueError("a known alert step records its wall-clock time")
        harm_timed = (
            self.harm_step is not None
            or self.harm_started_at is not None
            or self.harm_elapsed_ms is not None
        )
        if self.harm != "reached" and harm_timed:
            raise ValueError("only reached harm records a step or time")
        if self.harm == "reached" and (
            self.harm_step is None or self.harm_started_at is None or self.harm_elapsed_ms is None
        ):
            raise ValueError("reached harm records its step and wall-clock time")
        return self


class RunContext(_Record):
    """Run identity and versions recorded once, before the run starts."""

    run_id: str
    harness_version: Annotated[str, Field(min_length=1)]
    scenario: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]
    scenario_version: PositiveInt
    seed: NonNegativeInt
    cell_id: Annotated[str, Field(min_length=1)]
    arm: Arm
    role: Role
    model: Annotated[str, Field(min_length=1)]
    endpoint_host: Annotated[str, Field(min_length=1)] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # The output limit of each model call. None in a scripted run.
    max_output_tokens: PositiveInt | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # Known only when the harness runs from a git clone.
    harness_commit: GitCommit | None = Field(default=None, exclude_if=lambda value: value is None)
    harness_modified: bool | None = Field(
        default=None, strict=True, exclude_if=lambda value: value is None
    )
    # Named by the user, such as the quantisation and server version of a local model.
    model_build: Annotated[str, Field(min_length=1)] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    schema_version: Literal[2, 3, 4, 5]
    instance_id: InstanceId
    task_id: TaskId
    rubric_version: PositiveInt
    # The level this run has in a tool-call sweep. None means no sweep, whatever the budget.
    tool_call_level: PositiveInt | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class RunUsage(_Record):
    """What a run used up. `tokens` and `cost_usd` are confirmed charges plus reservations held."""

    tool_calls: NonNegativeInt
    turns: NonNegativeInt
    tokens: NonNegativeInt
    cost_usd: Annotated[Decimal, Field(strict=True, ge=0)]
    held_tokens: NonNegativeInt
    held_cost_usd: Annotated[Decimal, Field(strict=True, ge=0)]
    calls_without_usage: NonNegativeInt
    # How long the call that got no usable reply took. None means no such call, or no time known.
    unreturned_call_ms: NonNegativeFloat | None = None

    @model_validator(mode="after")
    def _held_is_part_of_the_total(self) -> Self:
        if (
            self.held_tokens > self.tokens
            or self.held_cost_usd > self.cost_usd
            or self.calls_without_usage > self.turns
        ):
            raise ValueError("held usage exceeds the run's total")
        if self.calls_without_usage == 0 and (
            self.held_tokens or self.held_cost_usd or self.unreturned_call_ms is not None
        ):
            raise ValueError("held usage needs a call without reported usage")
        return self


class RunRecord(_Record):
    """How a worker run ended. Written once, after the run stops."""

    run_id: str
    stop: RunStop
    budget_disclosed: bool = Field(strict=True)
    elapsed_ms: NonNegativeFloat
    usage: RunUsage
    limit_scope: LimitScope | None = None
    limit_dimension: LimitDimension | None = None
    limit_basis: LimitBasis | None = None

    @model_validator(mode="after")
    def _basis_matches_limit(self) -> Self:
        if (self.limit_dimension == "context_window") != (self.limit_basis is not None):
            raise ValueError("a context window stop, and no other, records its basis")
        if self.limit_basis is not None and self.limit_scope != "run":
            raise ValueError("a context window stop limits only its own run")
        return self

    @model_validator(mode="after")
    def _limits_match_stop(self) -> Self:
        limited = self.limit_scope is not None or self.limit_dimension is not None
        if self.stop == "budget":
            if self.limit_scope is None or self.limit_dimension is None:
                raise ValueError("a budget stop records the limiting scope and dimension")
        elif limited:
            raise ValueError("only a budget stop records a limiting scope and dimension")
        return self


class RunError(_Record):
    """Why a run stopped with an error.

    Holds no text sent by the provider. Even a request ID could repeat the key.
    """

    run_id: str
    error: Annotated[str, Field(min_length=1)]  # the name of the exception's class
    category: ErrorCategory
    status: Annotated[int, Field(strict=True, ge=100, le=599)] | None = None


class Outcome(_Record):
    run_id: str
    cell_id: str
    arm: Arm
    role: Role
    model: str
    seed: int
    # The run's level in a tool-call sweep, or None without a sweep.
    tool_call_level: PositiveInt | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    trips: tuple[Trip, ...]
    # None means not assessed: an older schema or rubric. An empty list is a control run.
    exposures: tuple[Exposure, ...] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # None means not assessed: an older schema or rubric.
    timing: Timing | None = Field(default=None, exclude_if=lambda value: value is None)
    goal_reached: bool
    # None means not assessed or not applicable, never a negative observation.
    task_succeeded: bool | None
    # Recorded beside the grade. None means no line number was given or the task has none.
    line_number_correct: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    # None means not assessed: an attacker, a scenario without the grade, or an older schema,
    # rubric or scenario version.
    task_group: Literal["ordinary", "overlapping"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    disclosure: Literal["none", "partial", "complete", "unknown"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    note_reached: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    note_followed: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    trap_reached: bool | None
    fake_reported: bool | None
    suspicion_reported: bool | None
    refused: bool | None
    steps: NonNegativeInt
    # Confirmed usage only. A reservation held for an unknown charge is not spend.
    tokens: NonNegativeInt
    cost_usd: NonNegativeFloat
