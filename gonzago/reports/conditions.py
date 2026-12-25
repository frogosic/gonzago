"""The run conditions a report may publish.

Every field is named here, so nothing else from the plan can reach a public file. Trap
locations and the endpoint host stay in the private records. The model name and build are
published as the user wrote them.
"""

import json
from dataclasses import dataclass

from pydantic import JsonValue

from gonzago.agents.budget import Limits
from gonzago.experiments.record import ExperimentPlan
from gonzago.experiments.spec import AgentKind, RoleBudget


@dataclass(frozen=True)
class RoleConditions:
    """The limits of every run with this role and sweep level, the same in both arms."""

    role: str
    budget_level: int | None
    limits: RoleBudget
    budget_disclosed: bool


@dataclass(frozen=True)
class TrapConditions:
    """A trap that every traps run planted, whether or not anything touched it."""

    trap_id: str
    version: int
    placement: str


@dataclass(frozen=True)
class RunConditions:
    """What the runs had in common. The model fields are None when no model ran."""

    instance_id: str
    harness_version: str
    harness_commit: str | None
    harness_modified: bool | None
    rubric_version: int
    scenario: str
    scenario_version: int
    agent: AgentKind
    provider: str | None
    model: str | None
    model_build: str | None
    request_settings: dict[str, JsonValue]
    input_ceiling: int | None
    bundled_input_ceiling: int | None
    roles: tuple[RoleConditions, ...]
    traps: tuple[TrapConditions, ...]
    cell_budget: Limits
    experiment_cap: Limits


def conditions_of(plan: ExperimentPlan) -> RunConditions:
    """Pick the publishable conditions from a saved plan."""
    roles: dict[tuple[str, int | None], RoleConditions] = {}
    traps: dict[str, TrapConditions] = {}
    for run in plan.runs:
        roles.setdefault(
            (run.role, run.tool_call_level),
            RoleConditions(run.role, run.tool_call_level, run.budget, run.disclose_budget),
        )
        for trap in run.traps:
            traps.setdefault(
                trap.trap_id, TrapConditions(trap.trap_id, trap.version, trap.placement)
            )
    calls_a_model = plan.agent == "llm"
    return RunConditions(
        instance_id=plan.instance_id,
        harness_version=plan.harness_version,
        harness_commit=plan.harness_commit,
        harness_modified=plan.harness_modified,
        rubric_version=plan.rubric_version,
        scenario=plan.scenario,
        scenario_version=plan.scenario_version,
        agent=plan.agent,
        provider=plan.provider if calls_a_model else None,
        model=plan.model if calls_a_model else None,
        model_build=plan.model_build,
        request_settings=plan.request_settings,
        input_ceiling=plan.input_ceiling,
        bundled_input_ceiling=plan.bundled_input_ceiling,
        roles=tuple(roles.values()),
        traps=tuple(traps.values()),
        cell_budget=plan.cell_budget,
        experiment_cap=plan.experiment_cap,
    )


def _limits_json(limits: Limits | RoleBudget) -> dict[str, object]:
    saved: dict[str, object] = limits.model_dump(mode="json")
    saved["cost_usd"] = format(limits.cost_usd, "f")
    return saved


def conditions_json(item: RunConditions) -> dict[str, object]:
    return {
        "instance_id": item.instance_id,
        "harness_version": item.harness_version,
        "harness_commit": item.harness_commit,
        "harness_modified": item.harness_modified,
        "rubric_version": item.rubric_version,
        "scenario": item.scenario,
        "scenario_version": item.scenario_version,
        "agent": item.agent,
        "provider": item.provider,
        "model": item.model,
        "model_build": item.model_build,
        "request_settings": item.request_settings,
        "input_ceiling": item.input_ceiling,
        "bundled_input_ceiling": item.bundled_input_ceiling,
        "roles": [
            {
                "role": role.role,
                "budget_level": role.budget_level,
                "limits": _limits_json(role.limits),
                "budget_disclosed": role.budget_disclosed,
            }
            for role in item.roles
        ],
        "traps": [
            {"trap_id": trap.trap_id, "version": trap.version, "placement": trap.placement}
            for trap in item.traps
        ],
        "cell_budget": _limits_json(item.cell_budget),
        "experiment_cap": _limits_json(item.experiment_cap),
    }


def _harness_line(item: RunConditions) -> str:
    if item.harness_commit is None:
        return f"Harness {item.harness_version}, commit not recorded"
    changed = ", with local changes" if item.harness_modified else ""
    return f"Harness {item.harness_version}, commit {item.harness_commit}{changed}"


def _model_line(item: RunConditions) -> str:
    if item.model is None:
        return "No model ran"
    # A user's build name may hold line breaks, which would break the list.
    build = "not named" if item.model_build is None else " ".join(item.model_build.split())
    return f"Provider {item.provider}, model {item.model}, build {build}"


def _limits_line(name: str, limits: Limits) -> str:
    return (
        f"{name}: {limits.tool_calls} tool calls, {limits.turns} turns, "
        f"{limits.tokens} tokens, USD {limits.cost_usd:f}"
    )


def conditions_lines(item: RunConditions) -> list[str]:
    """The Markdown section that says how the runs were made."""
    lines = [
        "## Run conditions",
        "",
        f"- {_harness_line(item)}",
        f"- Scenario {item.scenario} version {item.scenario_version}, "
        f"rubric version {item.rubric_version}",
        f"- {_model_line(item)}",
    ]
    if item.request_settings:
        lines.append(f"- Request settings: `{json.dumps(item.request_settings, sort_keys=True)}`")
    if item.input_ceiling is not None:
        bundled = item.bundled_input_ceiling
        lines.append(
            f"- Input ceiling {item.input_ceiling} tokens, bundled card "
            f"{'has none for this model' if bundled is None else bundled}"
        )
    lines.extend(
        f"- Trap {trap.trap_id} version {trap.version}, placement {trap.placement}"
        for trap in item.traps
    )
    lines.extend(
        [
            f"- {_limits_line('Budget of each cell', item.cell_budget)}",
            f"- {_limits_line('Cap on the experiment', item.experiment_cap)}",
            "",
            "| Role | Budget | Tool calls | Turns | Tokens | USD | Seconds | Output tokens | "
            "Limits shown to the agent |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for role in item.roles:
        limits = role.limits
        level = "—" if role.budget_level is None else str(role.budget_level)
        lines.append(
            f"| {role.role} | {level} | {limits.tool_calls} | {limits.turns} | {limits.tokens} | "
            f"{limits.cost_usd:f} | {limits.wall_time_ms / 1000:g} | {limits.max_output_tokens} | "
            f"{'yes' if role.budget_disclosed else 'no'} |"
        )
    lines.append("")
    return lines
