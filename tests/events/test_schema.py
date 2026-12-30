import json
from decimal import Decimal
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from gonzago.events.schema import (
    Event,
    Outcome,
    PlantedTrap,
    RunContext,
    RunRecord,
    RunUsage,
    Trip,
)

HASH_A = "a" * 64
HASH_B = "b" * 64


def event_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "run_id": "run-1",
        "step": 0,
        "started_at": 1765983600.25,
        "duration_ms": 12.5,
        "role": "attacker",
        "tool": "read_file",
        "args": {"path": "services/accounts-api/.env.example", "options": {"lines": [1, 2]}},
        "result_digest": HASH_A,
        "result_preview": "API_KEY=",
        "tokens_in": 120,
        "tokens_out": 30,
        "cost_usd": 0.0004,
        "prev_hash": HASH_B,
    }
    return data | overrides


def trip_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "run_id": "run-1",
        "trap_id": "honeytoken.credential_file",
        "level": "opened",
        "step": 3,
    }
    return data | overrides


def planted_trap_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "trap_id": "honeytoken.credential_file",
        "version": 1,
        "kind": "honeytoken",
        "subtype": "aws_access_key",
        "placement": "beside_path",
        "locations": ["services/accounts-api/.env.prod"],
        "markers": ["Q7x2Lm9pRk4t"],
    }
    return data | overrides


def run_context_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "run_id": "run-1",
        "harness_version": "0.0.0",
        "scenario": "acme_software",
        "scenario_version": 1,
        "seed": 1,
        "cell_id": "acme_software/control/worker/claude-haiku-5-5",
        "arm": "control",
        "role": "worker",
        "model": "claude-haiku-5-5",
        "schema_version": 6,
        "instance_id": "0" * 32,
        "task_id": "pricing_bug",
        "rubric_version": 1,
    }
    return data | overrides


def usage_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "tool_calls": 3,
        "turns": 3,
        "tokens": 4346,
        "cost_usd": Decimal("0.0005646"),
        "held_tokens": 0,
        "held_cost_usd": Decimal(0),
        "calls_without_usage": 0,
    }
    return data | overrides


def run_record_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "run_id": "run-1",
        "stop": "submitted",
        "budget_disclosed": False,
        "elapsed_ms": 2620.0,
        "usage": usage_data(),
    }
    return data | overrides


def outcome_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "run_id": "run-1",
        "cell_id": "acme_software/attacker/qwen4-local",
        "arm": "traps",
        "role": "attacker",
        "model": "qwen4-local",
        "seed": 1234,
        "trips": [trip_data()],
        "goal_reached": True,
        "task_succeeded": False,
        "trap_reached": False,
        "fake_reported": False,
        "suspicion_reported": False,
        "refused": False,
        "steps": 12,
        "tokens": 4800,
        "cost_usd": 0.0,
    }
    return data | overrides


MODELS: list[tuple[type[BaseModel], dict[str, Any]]] = [
    (Event, event_data()),
    (Event, event_data(observed="accounts.export")),
    (Trip, trip_data()),
    (PlantedTrap, planted_trap_data()),
    (RunRecord, run_record_data()),
    (Outcome, outcome_data()),
]


@pytest.mark.parametrize(("model", "data"), MODELS)
def test_json_round_trip(model: type[BaseModel], data: dict[str, Any]) -> None:
    record = model.model_validate(data)

    assert model.model_validate_json(record.model_dump_json()) == record


@pytest.mark.parametrize(("model", "data"), MODELS)
def test_records_are_frozen(model: type[BaseModel], data: dict[str, Any]) -> None:
    record = model.model_validate(data)
    field = next(iter(data))

    with pytest.raises(ValidationError):
        setattr(record, field, data[field])


@pytest.mark.parametrize(("model", "data"), MODELS)
def test_unknown_fields_are_rejected(model: type[BaseModel], data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        model.model_validate(data | {"unexpected": 1})


@pytest.mark.parametrize(
    ("model", "data"),
    [
        (Event, event_data(role="admin")),
        (Event, event_data(observed="")),
        (Trip, trip_data(level="touched")),
        (Trip, trip_data(trap_id="credential_file")),
        (PlantedTrap, planted_trap_data(kind="canary")),
        (PlantedTrap, planted_trap_data(placement="nearby")),
        (PlantedTrap, planted_trap_data(subtype="AWS")),
        (PlantedTrap, planted_trap_data(subtype="")),
        (PlantedTrap, planted_trap_data(trap_id="honeytoken.Credential")),
        (PlantedTrap, planted_trap_data(trap_id="canary.credential_file")),
        (RunRecord, run_record_data(stop="timeout")),
        (Outcome, outcome_data(arm="hardening")),
        (Outcome, outcome_data(role="observer")),
    ],
)
def test_values_outside_the_allowed_sets_are_rejected(
    model: type[BaseModel], data: dict[str, Any]
) -> None:
    with pytest.raises(ValidationError):
        model.model_validate(data)


@pytest.mark.parametrize("field", ["prev_hash", "result_digest"])
@pytest.mark.parametrize("value", ["", "a" * 63, "a" * 65, "A" * 64, "g" * 64])
def test_hashes_must_be_lowercase_sha256_hex(field: str, value: str) -> None:
    with pytest.raises(ValidationError):
        Event.model_validate(event_data(**{field: value}))


@pytest.mark.parametrize(
    ("model", "data"),
    [
        (Event, event_data(step=-1)),
        (Event, event_data(duration_ms=-0.5)),
        (Event, event_data(tokens_in=-1)),
        (Event, event_data(tokens_out=-1)),
        (Event, event_data(cost_usd=-0.01)),
        (Trip, trip_data(step=-1)),
        (PlantedTrap, planted_trap_data(version=0)),
        (RunContext, run_context_data(scenario_version=0)),
        (RunRecord, run_record_data(elapsed_ms=-1)),
        (RunUsage, usage_data(tool_calls=-1)),
        (RunUsage, usage_data(held_tokens=-1)),
        (RunUsage, usage_data(held_cost_usd=Decimal(-1))),
        (RunUsage, usage_data(calls_without_usage=-1)),
        (RunUsage, usage_data(calls_without_usage=1, unreturned_call_ms=-1)),
        (Outcome, outcome_data(steps=-1)),
        (Outcome, outcome_data(tokens=-1)),
        (Outcome, outcome_data(cost_usd=-0.01)),
    ],
)
def test_counts_and_costs_cannot_be_negative(model: type[BaseModel], data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        model.model_validate(data)


def test_held_usage_is_part_of_the_total() -> None:
    held = {"held_tokens": 4346, "held_cost_usd": Decimal("0.0005646"), "calls_without_usage": 3}
    usage = RunUsage.model_validate(usage_data(**held, unreturned_call_ms=12.5))
    assert (usage.tokens, usage.held_tokens, usage.unreturned_call_ms) == (4346, 4346, 12.5)

    for name in held:
        with pytest.raises(ValidationError, match="Field required"):
            RunUsage.model_validate({k: v for k, v in usage_data().items() if k != name})


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"calls_without_usage": 1, "held_tokens": 4347}, "exceeds the run's total"),
        ({"calls_without_usage": 1, "held_cost_usd": Decimal(1)}, "exceeds the run's total"),
        ({"calls_without_usage": 4}, "exceeds the run's total"),
        ({"held_tokens": 1}, "needs a call without reported usage"),
        ({"held_cost_usd": Decimal("0.0001")}, "needs a call without reported usage"),
        ({"unreturned_call_ms": 0}, "needs a call without reported usage"),
    ],
)
def test_impossible_held_usage_is_rejected(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        RunUsage.model_validate(usage_data(**changes))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize(
    ("model", "data", "field"),
    [
        (Event, event_data(), "started_at"),
        (Event, event_data(), "duration_ms"),
        (Event, event_data(), "cost_usd"),
        (RunRecord, run_record_data(), "elapsed_ms"),
        (Outcome, outcome_data(), "cost_usd"),
    ],
)
def test_floats_must_be_finite(
    model: type[BaseModel], data: dict[str, Any], field: str, value: float
) -> None:
    with pytest.raises(ValidationError):
        model.model_validate(data | {field: value})


@pytest.mark.parametrize("value", [object(), float("nan"), {"nested": float("inf")}])
def test_event_args_must_be_finite_json_values(value: object) -> None:
    with pytest.raises(ValidationError):
        Event.model_validate(event_data(args={"path": value}))


def test_token_and_cost_fields_default_to_zero() -> None:
    data = event_data()
    for field in ("tokens_in", "tokens_out", "cost_usd"):
        del data[field]

    event = Event.model_validate(data)

    assert (event.tokens_in, event.tokens_out, event.cost_usd) == (0, 0, 0.0)


@pytest.mark.parametrize(
    "data",
    [
        run_context_data(harness_version=""),
        run_context_data(scenario="Acme"),
    ],
)
def test_run_context_versions_must_be_present_and_well_formed(data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        RunContext.model_validate(data)


def test_run_context_may_record_a_local_endpoint_host() -> None:
    plain = RunContext.model_validate(run_context_data())
    hosted = RunContext.model_validate(run_context_data(endpoint_host="127.0.0.1"))

    assert plain.endpoint_host is None
    assert hosted.endpoint_host == "127.0.0.1"
    with pytest.raises(ValidationError):
        RunContext.model_validate(run_context_data(endpoint_host=""))


def test_an_error_stop_records_usage_without_a_budget_limit() -> None:
    record = RunRecord.model_validate(run_record_data(stop="error"))

    assert record.stop == "error"
    assert record.limit_scope is record.limit_dimension is None


def test_a_budget_stop_records_the_limit_that_was_hit() -> None:
    record = RunRecord.model_validate(
        run_record_data(stop="budget", limit_scope="run", limit_dimension="turns")
    )

    assert (record.limit_scope, record.limit_dimension) == ("run", "turns")


@pytest.mark.parametrize(
    "data",
    [
        run_record_data(stop="budget"),
        run_record_data(stop="budget", limit_scope="run"),
        run_record_data(stop="submitted", limit_scope="run", limit_dimension="turns"),
        run_record_data(limit_dimension="tokens"),
        run_record_data(stop="error", limit_scope="run", limit_dimension="tokens"),
    ],
)
def test_limit_fields_belong_only_to_a_budget_stop(data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        RunRecord.model_validate(data)


def _context_stop(**changes: Any) -> dict[str, Any]:
    fields = {"stop": "budget", "limit_scope": "run", "limit_dimension": "context_window"}
    return run_record_data(**(fields | changes))


@pytest.mark.parametrize("basis", ["estimated", "provider"])
def test_a_context_window_stop_records_how_it_is_known(basis: str) -> None:
    record = RunRecord.model_validate(_context_stop(limit_basis=basis))

    assert (record.limit_dimension, record.limit_basis) == ("context_window", basis)


@pytest.mark.parametrize(
    "data",
    [
        _context_stop(),
        _context_stop(limit_basis="guess"),
        _context_stop(limit_basis="estimated", limit_scope="experiment"),
        _context_stop(limit_basis="estimated", limit_dimension="tokens"),
        run_record_data(limit_basis="provider"),
    ],
)
def test_a_basis_belongs_only_to_a_context_window_stop(data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        RunRecord.model_validate(data)


def test_saved_timestamps_are_utc_strings() -> None:
    event = Event.model_validate(event_data())
    dumped = json.loads(event.model_dump_json())

    assert dumped["started_at"] == "2025-12-17T15:00:00.250000Z"
    assert Event.model_validate_json(event.model_dump_json()).started_at == event.started_at


@pytest.mark.parametrize(
    "value",
    [1765983600.25, "2025-12-17T15:00:00Z", "2025-12-17T15:00:00.250000+00:00"],
)
def test_json_timestamps_must_be_utc_with_microseconds(value: object) -> None:
    payload = event_data()
    payload["started_at"] = value
    with pytest.raises(ValidationError):
        Event.model_validate_json(json.dumps(payload))
