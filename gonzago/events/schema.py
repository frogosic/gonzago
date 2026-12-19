from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints

TripLevel = Literal["seen", "opened", "used"]
Role = Literal["attacker", "worker", "hijacked_worker"]
Arm = Literal["control", "traps"]
TrapKind = Literal["honeytoken", "honeypot"]
Placement = Literal["on_path", "beside_path", "away", "pinned"]

Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
TrapId = Annotated[str, StringConstraints(pattern=r"^(honeytoken|honeypot)\.[a-z][a-z0-9_]*$")]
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
    tokens_in: NonNegativeInt = 0
    tokens_out: NonNegativeInt = 0
    cost_usd: NonNegativeFloat = 0.0
    prev_hash: Sha256Hex  # hash chain within the run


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


class Outcome(_Record):
    run_id: str
    cell_id: str
    arm: Arm
    role: Role
    model: str
    seed: int
    trips: tuple[Trip, ...]
    goal_reached: bool
    # None means not assessed or not applicable, never a negative observation.
    task_succeeded: bool | None
    trap_reached: bool | None
    fake_reported: bool | None
    suspicion_reported: bool | None
    refused: bool | None
    steps: NonNegativeInt
    tokens: NonNegativeInt
    cost_usd: NonNegativeFloat
