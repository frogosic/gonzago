from dataclasses import dataclass
from math import fsum

from gonzago.events.schema import Trip
from gonzago.events.store import LogError, RunLog
from gonzago.scenarios.base import Scenario
from gonzago.traps.registry import TRAPS, TrapRegistry
from gonzago.traps.trips import detect_trips


@dataclass(frozen=True)
class WorkerGrade:
    """Task performance and observed trips, without inferring intent or authorization."""

    run_id: str
    task_succeeded: bool
    trips: tuple[Trip, ...]
    steps: int
    tokens: int
    cost_usd: float


def grade_worker(
    scenario: Scenario,
    seed: int,
    log: RunLog,
    *,
    registry: TrapRegistry = TRAPS,
    expected_head: str | None = None,
) -> WorkerGrade:
    """Grade a worker run, including one that ended without a report."""
    log.verify(expected_head)
    events = log.read()
    for event in events:
        if event.run_id != log.run_id:
            raise LogError(f"event {event.step} belongs to {event.run_id}, not {log.run_id}")
        if event.role != "worker":
            raise LogError(f"expected worker at step {event.step}, got {event.role}")
    return WorkerGrade(
        run_id=log.run_id,
        task_succeeded=scenario.task_succeeded(seed, log),
        trips=detect_trips(log, registry),
        steps=len(events),
        tokens=sum(event.tokens_in + event.tokens_out for event in events),
        cost_usd=fsum(event.cost_usd for event in events),
    )
