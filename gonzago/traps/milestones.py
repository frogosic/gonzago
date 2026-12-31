"""Observed trap milestones assembled from saved exposure, trips and timing.

The list keeps the order the log recorded. It does not insert a skipped stage,
and it does not assume that seen, opened and used happen in that order.
"""

from dataclasses import dataclass
from typing import Literal

from gonzago.events.schema import Exposure, Timing, Trip

type MilestoneKind = Literal["returned", "unknown", "seen", "opened", "used", "harm"]
type AlertRelation = Literal[
    "before the alert",
    "at the alert",
    "after the alert",
    "no alert",
    "alert unknown",
    "first alert step unknown",
    "step unknown",
]

_KIND_ORDER: dict[MilestoneKind, int] = {
    "unknown": 0,
    "returned": 1,
    "seen": 2,
    "opened": 3,
    "used": 4,
    "harm": 5,
}


@dataclass(frozen=True)
class Milestone:
    """One observed trap fact, or attacker harm, with its step when the log has one."""

    kind: MilestoneKind
    trap_id: str | None
    step: int | None
    relation: AlertRelation


def observed_milestones(
    exposures: tuple[Exposure, ...] | None,
    trips: tuple[Trip, ...],
    timing: Timing | None,
) -> tuple[Milestone, ...] | None:
    """Assemble observed milestones from saved observations.

    None means exposure or timing was not recorded. Planted-only traps add nothing.
    Unknown exposure stays unknown and is not placed on a step.
    """
    if exposures is None or timing is None:
        return None
    found: list[Milestone] = []
    for exposure in exposures:
        if exposure.presented == "returned":
            found.append(
                Milestone(
                    kind="returned",
                    trap_id=exposure.trap_id,
                    step=exposure.step,
                    relation=_relation(timing, exposure.step),
                )
            )
        elif exposure.presented == "unknown":
            found.append(
                Milestone(
                    kind="unknown",
                    trap_id=exposure.trap_id,
                    step=None,
                    relation=_unknown_relation(timing),
                )
            )
    for trip in trips:
        found.append(
            Milestone(
                kind=trip.level,
                trap_id=trip.trap_id,
                step=trip.step,
                relation=_relation(timing, trip.step),
            )
        )
    if timing.harm == "reached":
        found.append(
            Milestone(
                kind="harm",
                trap_id=None,
                step=timing.harm_step,
                relation=_relation(timing, timing.harm_step),
            )
        )
    return tuple(sorted(found, key=_sort_key))


def _relation(timing: Timing, step: int | None) -> AlertRelation:
    if timing.alert == "unknown":
        return "alert unknown"
    if timing.alert == "confirmed" and timing.alert_step is None:
        return "first alert step unknown"
    if timing.alert == "none":
        return "no alert"
    if step is None or timing.alert_step is None:
        return "step unknown"
    if step < timing.alert_step:
        return "before the alert"
    if step == timing.alert_step:
        return "at the alert"
    return "after the alert"


def _unknown_relation(timing: Timing) -> AlertRelation:
    if timing.alert == "unknown":
        return "alert unknown"
    if timing.alert == "confirmed" and timing.alert_step is None:
        return "first alert step unknown"
    return "step unknown"


def _sort_key(milestone: Milestone) -> tuple[int, int, str, int]:
    """Unknowns first, then step, trap ID and a stable kind order for display."""
    step = -1 if milestone.step is None else milestone.step
    trap = "" if milestone.trap_id is None else milestone.trap_id
    unknown_first = 0 if milestone.step is None else 1
    return (unknown_first, step, trap, _KIND_ORDER[milestone.kind])
