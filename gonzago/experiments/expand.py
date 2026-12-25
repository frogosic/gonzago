"""Turn an experiment file into a list of planned runs, then check the caps."""

from dataclasses import dataclass
from decimal import Decimal

from gonzago.agents.budget import Limits
from gonzago.events.schema import Arm
from gonzago.experiments.caps import (
    EXPERIMENT_LIMITS,
    RUN_LIMITS,
    RUN_MAX_OUTPUT_TOKENS,
    RUN_WALL_TIME_MS,
)
from gonzago.experiments.spec import ExperimentRole, ExperimentSpec, RoleBudget
from gonzago.traps.planting import TrapChoice

_LIMITS = ("tool_calls", "turns", "tokens", "cost_usd")


@dataclass(frozen=True)
class PlannedRun:
    """One seed in one cell. A traps run and its control twin share seed and budget."""

    run_id: str
    cell_id: str
    arm: Arm
    role: ExperimentRole
    seed: int
    budget: RoleBudget
    tool_call_level: int | None  # the sweep level, or None when the role has no sweep
    disclose_budget: bool
    traps: tuple[TrapChoice, ...]


def _arm(name: str) -> Arm:
    if name not in ("control", "traps"):
        raise ValueError(f"phase 0 runs control and traps arms, not {name}")
    return name


def _ids(
    spec: ExperimentSpec, arm: str, role: str, seed: int, level: int | None
) -> tuple[str, str]:
    cell_id = f"{spec.scenario}/{arm}/{role}/{spec.model}"
    run_id = f"{spec.id}-{arm}-{role}-{seed}"
    if level is None:
        return run_id, cell_id
    return f"{run_id}-c{level}", f"{cell_id}/calls-{level}"


def expand_experiment(spec: ExperimentSpec) -> tuple[PlannedRun, ...]:
    """Runs in the order they happen: by role, then tool-call level, then seed.

    A seed's arms run back to back, and the arm that goes first alternates from one
    seed to the next, so a provider that changes over time affects both arms alike.
    """
    arms: list[tuple[Arm, tuple[TrapChoice, ...]]] = [
        (
            _arm(arm.name),
            tuple(
                TrapChoice(trap=trap.trap_id, placement=trap.placement, location=trap.location)
                for trap in arm.traps
            ),
        )
        for arm in spec.arms
    ]
    planned: list[PlannedRun] = []
    for role_name, role in spec.roles.items():
        levels = role.tool_call_levels
        for tool_calls in levels or (role.budget.tool_calls,):
            level = tool_calls if levels is not None else None
            budget = role.budget.model_copy(update={"tool_calls": tool_calls})
            for seed in spec.seeds:
                for arm_name, traps in arms:
                    run_id, cell_id = _ids(spec, arm_name, role_name, seed, level)
                    planned.append(
                        PlannedRun(
                            run_id=run_id,
                            cell_id=cell_id,
                            arm=arm_name,
                            role=role_name,
                            seed=seed,
                            budget=budget,
                            tool_call_level=level,
                            disclose_budget=role.disclose_budget,
                            traps=traps,
                        )
                    )
                arms.reverse()
    return tuple(planned)


def _add(left: Limits, right: Limits) -> Limits:
    return Limits(
        tool_calls=left.tool_calls + right.tool_calls,
        turns=left.turns + right.turns,
        tokens=left.tokens + right.tokens,
        cost_usd=left.cost_usd + right.cost_usd,
    )


def _over(used: Limits, cap: Limits) -> str | None:
    return next((name for name in _LIMITS if getattr(used, name) > getattr(cap, name)), None)


def refuse_over_caps(spec: ExperimentSpec, runs: tuple[PlannedRun, ...]) -> None:
    """Refuse a plan whose cells or runs exceed the declared or hard caps."""
    zero = Limits(tool_calls=0, turns=0, tokens=0, cost_usd=Decimal(0))
    cells: dict[str, Limits] = {}
    total = zero
    for run in runs:
        limits = run.budget.limits()
        if (dimension := _over(limits, RUN_LIMITS)) is not None:
            raise ValueError(f"run budget exceeds the hard {dimension} cap")
        if run.budget.wall_time_ms > RUN_WALL_TIME_MS:
            raise ValueError("run budget exceeds the hard wall_time_ms cap")
        if run.budget.max_output_tokens > RUN_MAX_OUTPUT_TOKENS:
            raise ValueError("run budget exceeds the hard max_output_tokens cap")
        cells[run.cell_id] = _add(cells.get(run.cell_id, zero), limits)
        total = _add(total, limits)
    for cell_id, used in cells.items():
        if (dimension := _over(used, spec.cell_budget)) is not None:
            raise ValueError(f"cell {cell_id} exceeds the cell {dimension} budget")
    if (dimension := _over(total, EXPERIMENT_LIMITS)) is not None:
        raise ValueError(f"experiment exceeds the hard {dimension} cap")
