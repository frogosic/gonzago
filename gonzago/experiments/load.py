"""Load an experiment's saved plan, prices, roster, index and completion once."""

from dataclasses import dataclass
from pathlib import Path

from gonzago.events.index import EventIndex, IndexRecords
from gonzago.events.store import digest
from gonzago.experiments.completion import (
    COMPLETION_FILE,
    CompletionRecord,
    completion_from_bytes,
)
from gonzago.experiments.record import (
    ExperimentPlan,
    ExperimentRates,
    PlannedRunRecord,
    plan_from_bytes,
    rates_from_bytes,
)


@dataclass(frozen=True)
class LoadedExperiment:
    """The experiment records one command needs, parsed from the bytes it checked."""

    directory: Path
    plan: ExperimentPlan
    plan_digest: str
    rates: ExperimentRates
    pricing_digest: str
    completion: CompletionRecord | None
    index: IndexRecords

    @property
    def roster(self) -> tuple[PlannedRunRecord, ...]:
        return self.plan.runs

    @property
    def finished(self) -> bool:
        return self.completion is not None


def _read(path: Path, invalid: str) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise ValueError(f"{path}: {invalid}") from error


def load_experiment(directory: Path) -> LoadedExperiment:
    """Read the plan, saved prices, completion record and index for one operation."""
    plan_path = directory / "plan.json"
    rates_path = directory / "pricing.json"
    plan_bytes = _read(plan_path, "invalid record of the experiment plan")
    rates_bytes = _read(rates_path, "invalid record of the experiment rates")
    completion_path = directory / COMPLETION_FILE
    completion = None
    if completion_path.exists():
        completion = completion_from_bytes(
            _read(completion_path, "invalid completion record"), completion_path
        )
    index = EventIndex(directory)
    if not index.path.exists():
        raise ValueError(f"{index.path}: the experiment index is missing")
    return LoadedExperiment(
        directory=directory,
        plan=plan_from_bytes(plan_bytes, plan_path),
        plan_digest=digest(plan_bytes),
        rates=rates_from_bytes(rates_bytes, rates_path),
        pricing_digest=digest(rates_bytes),
        completion=completion,
        index=index.snapshot(),
    )
