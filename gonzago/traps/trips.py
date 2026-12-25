from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from gonzago.events.evidence import RunEvidence
from gonzago.events.schema import Arm, Event, PlantedTrap, Trip, TripLevel
from gonzago.events.store import LogError
from gonzago.traps.registry import TRAPS, TrapRegistry


@runtime_checkable
class _DecoyCheck(Protocol):
    def reached(self, event: Event, result: bytes, planted: PlantedTrap) -> bool: ...


@dataclass(frozen=True)
class TrapAssessment:
    arm: Arm
    trips: tuple[Trip, ...]
    decoy_reached: bool | None
    markers: tuple[str, ...] = field(repr=False)


def assess_traps(log: RunEvidence, registry: TrapRegistry = TRAPS) -> TrapAssessment:
    """Check every response, including later successes after an initial rejected call."""
    planted = log.planted()
    if planted is None:
        raise LogError(f"run {log.run_id} has no record of what was planted")
    traps = [(record, registry.get(record.trap_id)) for record in planted]
    decoys = [(record, trap) for record, trap in traps if record.kind == "honeypot"]
    checks = [(record, trap) for record, trap in decoys if isinstance(trap, _DecoyCheck)]
    reached: bool | None = False if len(checks) == len(decoys) else None
    first: dict[tuple[str, TripLevel], int] = {}
    for event in log.read():
        result = log.read_result(event.result_digest)
        if reached is not True and any(trap.reached(event, result, rec) for rec, trap in checks):
            reached = True
        for record, trap in traps:
            level = trap.detect(event, result, record)
            if level is not None:
                first.setdefault((record.trap_id, level), event.step)
    ordered = sorted(first.items(), key=lambda item: (item[1], item[0][0]))
    trips = tuple(
        Trip(run_id=log.run_id, trap_id=trap_id, level=level, step=step)
        for (trap_id, level), step in ordered
    )
    markers = tuple(marker for record in planted for marker in record.markers)
    return TrapAssessment("traps" if planted else "control", trips, reached, markers)


def detect_trips(log: RunEvidence, registry: TrapRegistry = TRAPS) -> tuple[Trip, ...]:
    """The first step per trap and level, in step order."""
    return assess_traps(log, registry).trips
