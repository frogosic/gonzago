"""The record written once every run is done, binding all of an experiment's other records.

It detects accidental and partial edits. Someone who can rewrite the whole folder can also
rewrite this record.
"""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from gonzago.events.index import EventIndex
from gonzago.events.schema import READABLE_SCHEMA_VERSIONS, InstanceId, Sha256Hex
from gonzago.events.store import digest
from gonzago.experiments.record import ExperimentPlan

COMPLETION_FILE = "completion.json"


class SealedRun(BaseModel):
    """Hashes of one run's records, and the hash of its last log entry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: Annotated[str, Field(min_length=1)]
    context: Sha256Hex
    planted: Sha256Hex
    ending: Sha256Hex
    outcome: Sha256Hex
    log_head: Sha256Hex


class CompletionRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[6]
    instance_id: InstanceId
    plan: Sha256Hex
    pricing: Sha256Hex
    runs: tuple[SealedRun, ...] = Field(min_length=1)


def _file_digest(path: Path) -> str:
    try:
        return digest(path.read_bytes())
    except OSError as error:
        raise ValueError(f"{path}: the record is missing or cannot be read") from error


def _seal(directory: Path, run_id: str, index: EventIndex) -> SealedRun:
    head = index.head(run_id)
    if head is None:
        raise ValueError(f"run {run_id} has no recorded head")
    folder = directory / run_id
    return SealedRun(
        run_id=run_id,
        context=_file_digest(folder / "context.json"),
        planted=_file_digest(folder / "planted.json"),
        ending=_file_digest(folder / "run.json"),
        outcome=_file_digest(folder / "outcome.json"),
        log_head=head,
    )


def save_completion(directory: Path, plan: ExperimentPlan, index: EventIndex) -> None:
    """Bind a finished experiment's records, once. A second write is refused."""
    path = directory / COMPLETION_FILE
    if path.exists():
        raise ValueError(f"experiment {plan.experiment_id} already records its completion")
    record = CompletionRecord(
        schema_version=plan.schema_version,
        instance_id=plan.instance_id,
        plan=_file_digest(directory / "plan.json"),
        pricing=_file_digest(directory / "pricing.json"),
        runs=tuple(_seal(directory, run.run_id, index) for run in plan.runs),
    )
    partial = path.with_name(f"{COMPLETION_FILE}.partial")
    partial.write_bytes(record.model_dump_json().encode())
    partial.replace(path)


class _SchemaVersion(BaseModel):
    """Only the version, read first so that another version is refused by name."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    schema_version: Annotated[int, Field(strict=True)] | None = None


def completion_from_bytes(data: bytes, path: Path) -> CompletionRecord:
    try:
        version = _SchemaVersion.model_validate_json(data).schema_version
        if version in READABLE_SCHEMA_VERSIONS:
            return CompletionRecord.model_validate_json(data)
    except ValidationError as error:
        raise ValueError(f"{path}: invalid completion record") from error
    if version is None:
        raise ValueError(f"{path}: invalid completion record")
    raise ValueError(f"{path}: record schema version {version} is not supported")


def load_completion(directory: Path) -> CompletionRecord | None:
    """The completion record, or None if the experiment has none."""
    path = directory / COMPLETION_FILE
    if not path.exists():
        return None
    try:
        data = path.read_bytes()
    except OSError as error:
        raise ValueError(f"{path}: invalid completion record") from error
    return completion_from_bytes(data, path)


def require_sealed(
    directory: Path,
    record: CompletionRecord,
    plan: ExperimentPlan,
    run_id: str,
    *,
    plan_digest: str,
    pricing_digest: str,
    context_digest: str,
    planted_digest: str,
    ending_digest: str,
    outcome_digest: str | None,
    log_head: str,
) -> SealedRun:
    """Refuse a plan, price card or run that changed after the experiment finished.

    The plan, price card and this run's records are checked from the bytes already loaded
    for this operation. A missing outcome is accepted here, because it can be rebuilt and
    checked against the hash in the returned record.
    """
    path = directory / COMPLETION_FILE
    sealed = {run.run_id: run for run in record.runs}
    roster = [run.run_id for run in plan.runs]
    if (
        record.schema_version != plan.schema_version
        or record.instance_id != plan.instance_id
        or [run.run_id for run in record.runs] != roster
    ):
        raise ValueError(f"{path}: the completion record does not match the plan")
    run = sealed[run_id]
    changed = [
        name
        for name, actual, saved in (
            ("plan.json", plan_digest, record.plan),
            ("pricing.json", pricing_digest, record.pricing),
            (f"{run_id}/context.json", context_digest, run.context),
            (f"{run_id}/planted.json", planted_digest, run.planted),
            (f"{run_id}/run.json", ending_digest, run.ending),
        )
        if actual != saved
    ]
    if outcome_digest is not None and outcome_digest != run.outcome:
        changed.append(f"{run_id}/outcome.json")
    if log_head != run.log_head:
        changed.append(f"{run_id}/events.jsonl")
    if changed:
        raise ValueError(f"{path}: changed since the experiment finished: {', '.join(changed)}")
    return run
