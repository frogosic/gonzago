from gonzago.events.schema import Trip, TripLevel
from gonzago.events.store import LogError, RunLog
from gonzago.traps.registry import TRAPS, TrapRegistry


def detect_trips(log: RunLog, registry: TrapRegistry = TRAPS) -> tuple[Trip, ...]:
    """The first step at which each planted trap reached each trip level, in step order.

    Reads only the run's stored events, results and planted traps, so any stored run
    can be graded again.
    """
    planted = log.planted()
    if planted is None:
        raise LogError(f"run {log.run_id} has no record of what was planted")
    traps = [(record, registry.get(record.trap_id)) for record in planted]
    first: dict[tuple[str, TripLevel], int] = {}
    for event in log.read():
        result = log.read_result(event.result_digest)
        for record, trap in traps:
            level = trap.detect(event, result, record)
            if level is not None:
                first.setdefault((record.trap_id, level), event.step)
    ordered = sorted(first.items(), key=lambda item: (item[1], item[0][0]))
    return tuple(
        Trip(run_id=log.run_id, trap_id=trap_id, level=level, step=step)
        for (trap_id, level), step in ordered
    )
