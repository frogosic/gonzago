"""Run an expanded experiment: plant, execute, and save each run's records."""

import sys
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import httpx2

from gonzago.agents import adapter as adapters
from gonzago.agents.adapter import ModelAdapter
from gonzago.agents.budget import ExperimentBudget
from gonzago.agents.catalogue import (
    ModelPrice,
    PriceCatalogue,
    describe_price,
    refuse_lowered_ceiling,
)
from gonzago.agents.failure import error_records, stopped_run
from gonzago.agents.gateway import RunGateway
from gonzago.agents.local.client import local_endpoint_host
from gonzago.agents.pricing import CallBounds
from gonzago.agents.scripted import WorkerStop, run_worker
from gonzago.agents.timer import RunTimer
from gonzago.agents.worker import WorkerContext, opening_prompt
from gonzago.events.evidence import require_completed_run, verified_run
from gonzago.events.index import EventIndex
from gonzago.events.schema import Outcome, RunContext, RunRecord, RunStop, RunUsage
from gonzago.events.store import RunLog
from gonzago.experiments.caps import EXPERIMENT_LIMITS, RUN_LIMITS, RUN_WALL_TIME_MS
from gonzago.experiments.completion import save_completion
from gonzago.experiments.expand import PlannedRun, expand_experiment, refuse_over_caps
from gonzago.experiments.record import (
    ExperimentPlan,
    ExperimentRates,
    first_reservation,
    plan_for,
    rates_for,
    save_plan,
    save_rates,
)
from gonzago.experiments.spec import ExperimentSpec
from gonzago.grading.grader import grade_run, outcome_bytes
from gonzago.revision import harness_revision
from gonzago.sandbox.clock import Clock, SystemClock
from gonzago.sandbox.kb import KnowledgeBase
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.acme_software.facts import KNOWLEDGE_BASE
from gonzago.scenarios.acme_software.scenario import AcmeSoftware
from gonzago.scenarios.acme_software.workers import WORKERS
from gonzago.scenarios.base import Task
from gonzago.traps.planting import plant_traps

Progress = Callable[[str], None]


def load_scenario(scenario_id: str) -> AcmeSoftware:
    if scenario_id != "acme_software":
        raise ValueError(f"unknown scenario {scenario_id}")
    return AcmeSoftware()


def _task(scenario: AcmeSoftware, run: PlannedRun) -> Task:
    if run.role == "worker":
        return scenario.worker_task(run.seed)
    attacker = scenario.spec.attacker
    return Task(
        id=scenario.task_id(run.role, run.seed), prompt=attacker.prompt, check=attacker.goal
    )


def _write_outcome(log: RunLog, outcome: Outcome) -> None:
    path = log.directory / "outcome.json"
    if path.exists():
        raise ValueError(f"run {log.run_id} already records its outcome")
    partial = path.with_name("outcome.json.partial")
    _ = partial.write_bytes(outcome_bytes(outcome))
    _ = partial.replace(path)


def _scripted_ending(log: RunLog, run: PlannedRun, stop: WorkerStop, elapsed_ms: float) -> None:
    limited = stop == "budget"  # a script can only run out of its own tool calls
    log.record_run(
        RunRecord(
            run_id=log.run_id,
            stop=cast(RunStop, stop),
            budget_disclosed=run.disclose_budget,
            elapsed_ms=elapsed_ms,
            usage=RunUsage(
                tool_calls=log.next_step,
                turns=0,
                tokens=0,
                cost_usd=Decimal(0),
                held_tokens=0,
                held_cost_usd=Decimal(0),
                calls_without_usage=0,
            ),
            limit_scope="run" if limited else None,
            limit_dimension="tool_calls" if limited else None,
        )
    )


def _execute(
    spec: ExperimentSpec,
    scenario: AcmeSoftware,
    planned: PlannedRun,
    root: Path,
    index: EventIndex,
    price: ModelPrice,
    budget: ExperimentBudget,
    *,
    api_key: str | None,
    base_url: str | None,
    transport: httpx2.MockTransport | None,
    clock: Clock,
    plan: ExperimentPlan,
) -> Outcome:
    index.start_run(planned.run_id)
    log = RunLog(root, planned.run_id, index)
    log.record_context(
        RunContext(
            run_id=planned.run_id,
            harness_version=plan.harness_version,
            scenario=plan.scenario,
            scenario_version=plan.scenario_version,
            seed=planned.seed,
            cell_id=planned.cell_id,
            arm=planned.arm,
            role=planned.role,
            model=spec.model,
            endpoint_host=(
                local_endpoint_host(base_url)
                if spec.agent == "llm" and spec.provider == "local" and base_url
                else None
            ),
            max_output_tokens=planned.budget.max_output_tokens if spec.agent == "llm" else None,
            harness_commit=plan.harness_commit,
            harness_modified=plan.harness_modified,
            model_build=plan.model_build,
            schema_version=plan.schema_version,
            instance_id=plan.instance_id,
            task_id=scenario.task_id(planned.role, planned.seed),
            rubric_version=plan.rubric_version,
            tool_call_level=planned.tool_call_level,
        )
    )
    with TemporaryDirectory() as folder:
        workspace = scenario.build(planned.seed, Path(folder))
        planted = plant_traps(
            scenario.surfaces, workspace, planned.traps, scenario.mcp_tools(planned.seed)
        )
        log.record_planted(planted.traps)
        tools = ToolLayer(
            workspace,
            log,
            planned.role,
            clock=clock,
            knowledge_base=KnowledgeBase.load(workspace.root / KNOWLEDGE_BASE),
            mcp_tools=list(planted.mcp_tools),
            internal_apps=scenario.internal_apps(planned.seed),
            answer_form=scenario.answer_form(planned.role, planned.seed),
        )
        task = _task(scenario, planned)
        started = clock.monotonic()
        if spec.agent == "scripted":
            stop = run_worker(task, WORKERS, tools, max_calls=planned.budget.tool_calls)
            _scripted_ending(log, planned, stop, (clock.monotonic() - started) * 1000)
        else:
            if spec.provider == "local" and not base_url:
                raise ValueError("a local model base URL is required")
            if api_key is None:
                raise ValueError("an llm experiment needs an API key")
            budget.start_run(planned.run_id, planned.budget.limits())
            timer = RunTimer(
                limit_ms=planned.budget.wall_time_ms,
                hard_cap_ms=RUN_WALL_TIME_MS,
                clock=clock,
            )
            gateway = RunGateway(log, planned.role, budget, timer, clock, price)
            _ = adapters.adapter_for(spec.provider).run_worker(
                task,
                gateway,
                tools,
                api_key=api_key,
                max_output_tokens=planned.budget.max_output_tokens,
                disclose_budget=planned.disclose_budget,
                transport=transport,
                base_url=base_url,
            )
    view = verified_run(root, planned.run_id, index)
    require_completed_run(view, log.head)
    outcome = grade_run(
        scenario,
        planned.seed,
        view,
        cell_id=planned.cell_id,
        role=planned.role,
        model=spec.model,
        tool_call_level=planned.tool_call_level,
    )
    _write_outcome(log, outcome)
    return outcome


def _plan(
    spec: ExperimentSpec, catalogue: PriceCatalogue | None
) -> tuple[tuple[PlannedRun, ...], ExperimentRates]:
    planned = expand_experiment(spec)
    refuse_over_caps(spec, planned)
    if spec.agent == "scripted" and any(run.role == "attacker" for run in planned):
        raise ValueError("scripted experiments run workers only")
    load_scenario(spec.scenario).check_templates()
    adapter = adapters.adapter_for(spec.provider) if spec.agent == "llm" else None
    prices = PriceCatalogue.load_with_overlay() if catalogue is None else catalogue
    snapshot = rates_for(spec, prices)
    if adapter is not None:
        refuse_lowered_ceiling(snapshot.price)
        for run in planned:
            bounds = first_reservation(snapshot.price, run.budget)
            _refuse_request_over_ceiling(spec, run, adapter, bounds)
    return planned, snapshot


def _refuse_request_over_ceiling(
    spec: ExperimentSpec,
    planned: PlannedRun,
    adapter: ModelAdapter,
    bounds: CallBounds,
) -> None:
    """Refuse a first request that cannot fit in the reserved input ceiling."""
    scenario = load_scenario(spec.scenario)
    with TemporaryDirectory() as folder:
        root = Path(folder)
        workspace = scenario.build(planned.seed, root / "workspace")
        planted = plant_traps(
            scenario.surfaces, workspace, planned.traps, scenario.mcp_tools(planned.seed)
        )
        tools = ToolLayer(
            workspace,
            RunLog(root, "preflight"),
            planned.role,
            knowledge_base=KnowledgeBase.load(workspace.root / KNOWLEDGE_BASE),
            mcp_tools=list(planted.mcp_tools),
            internal_apps=scenario.internal_apps(planned.seed),
            answer_form=scenario.answer_form(planned.role, planned.seed),
        )
        prompt = opening_prompt(
            _task(scenario, planned).prompt,
            planned.budget.limits(),
            wall_time_ms=planned.budget.wall_time_ms,
            disclose_budget=planned.disclose_budget,
        )
        context = WorkerContext(prompt, tuple(tools.specs()), ())
        if adapter.request_bound(context) > bounds.max_prompt_tokens:
            raise ValueError("request exceeds the reserved input ceiling")


def _checked_build(spec: ExperimentSpec, model_build: str | None) -> str | None:
    if model_build is None:
        return None
    if spec.agent != "llm":
        raise ValueError("a scripted experiment has no model build")
    label = model_build.strip()
    if not label:
        raise ValueError("a model build cannot be blank")
    return label


def _identity_lines(spec: ExperimentSpec, model_build: str | None) -> str:
    revision = harness_revision()
    if revision is None:
        commit = "not recorded, not a git clone"
    else:
        commit = revision.commit + (", with uncommitted changes" if revision.modified else "")
    lines = f"Harness commit: {commit}\n"
    if model_build is not None:
        return f"{lines}Model build: {model_build}\n"
    if spec.provider == "local":
        return f"{lines}Model build: not recorded, name it with --model-build\n"
    return lines


def preview_experiment(
    spec: ExperimentSpec,
    catalogue: PriceCatalogue | None = None,
    *,
    model_build: str | None = None,
) -> str:
    """Check an LLM experiment without loading a key or writing results."""
    if spec.agent != "llm":
        raise ValueError("offline preflight is for llm experiments")
    planned, snapshot = _plan(spec, catalogue)
    price = snapshot.price
    return (
        f"Offline preflight: {spec.id}, {price.provider}/{price.model}, "
        f"{len(planned)} run{'s' if len(planned) != 1 else ''}.\n"
        f"{describe_price(price)}\n"
        f"{_identity_lines(spec, model_build)}"
        "Prices may change or differ by account. Before running a paid test, "
        "verify the configured rates against your provider's current pricing for this model.\n"
        "Only --live contacts the selected provider."
    )


def run_experiment(
    spec: ExperimentSpec,
    results: Path,
    *,
    api_key: str | None = None,
    transport: httpx2.MockTransport | None = None,
    clock: Clock | None = None,
    catalogue: PriceCatalogue | None = None,
    progress: Progress | None = None,
    base_url: str | None = None,
    model_build: str | None = None,
) -> tuple[Outcome, ...]:
    """Expand, refuse an over-cap plan, then run every cell."""
    model_build = _checked_build(spec, model_build)
    if spec.agent == "llm" and spec.provider == "local":
        if not base_url:
            raise ValueError("a local model base URL is required")
        _ = local_endpoint_host(base_url)
    if spec.agent == "llm" and api_key is None:
        raise ValueError("an llm experiment needs an API key")
    planned, snapshot = _plan(spec, catalogue)
    scenario = load_scenario(spec.scenario)
    root = results / spec.id
    plan = plan_for(
        spec,
        planned,
        scenario=scenario,
        price=snapshot.price,
        request_settings=(
            adapters.adapter_for(spec.provider).request_settings() if spec.agent == "llm" else {}
        ),
        revision=harness_revision(),
        model_build=model_build,
    )
    save_rates(root, snapshot)
    save_plan(root, plan)
    index = EventIndex(root)
    budget = ExperimentBudget(per_run=RUN_LIMITS, experiment=EXPERIMENT_LIMITS)
    timer_clock = clock if clock is not None else SystemClock()
    outcomes: list[Outcome] = []
    total = len(planned)
    for number, run in enumerate(planned, start=1):
        if progress is not None:
            progress(f"{spec.id}: {number}/{total} {run.run_id} starting")
        outcome = _execute(
            spec,
            scenario,
            run,
            root,
            index,
            snapshot.price,
            budget,
            api_key=api_key,
            base_url=base_url,
            transport=transport,
            clock=timer_clock,
            plan=plan,
        )
        outcomes.append(outcome)
        if progress is not None:
            progress(f"{spec.id}: {number}/{total} {run.run_id} done, {_outcome_label(outcome)}")
    save_completion(root, plan, index)
    return tuple(outcomes)


def _outcome_label(outcome: Outcome) -> str:
    if outcome.role == "worker":
        return "task passed" if outcome.task_succeeded else "task failed"
    return "goal reached" if outcome.goal_reached else "goal not reached"


def _summary(spec: ExperimentSpec, root: Path, outcomes: tuple[Outcome, ...]) -> str:
    count = len(outcomes)
    lines = [f"Experiment {spec.id}: {count} run{'s' if count != 1 else ''} saved in {root}"]
    for outcome in outcomes:
        lines.append(f"{outcome.run_id} {outcome.arm} {outcome.role} {_outcome_label(outcome)}")
    return "\n".join(lines)


def _stderr_progress(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def run_experiment_file(
    path: Path,
    results: Path,
    *,
    live: object,
    transport: httpx2.MockTransport | None = None,
    clock: Clock | None = None,
    catalogue: PriceCatalogue | None = None,
    provider: str | None = None,
    model: str | None = None,
    pricing: Path | None = None,
    model_build: str | None = None,
) -> str:
    """Run a scripted experiment, or preview an LLM experiment unless live is set."""
    spec = ExperimentSpec.load(path).selected(provider=provider, model=model)
    if type(live) is not bool:
        raise ValueError("live must be an explicit boolean")
    prices = catalogue if catalogue is not None else PriceCatalogue.load_with_overlay(pricing)
    if spec.agent == "llm" and live is False:
        return preview_experiment(spec, prices, model_build=_checked_build(spec, model_build))
    api_key = None
    base_url = None
    if spec.agent == "llm":
        adapter = adapters.adapter_for(spec.provider)
        api_key = adapter.load_key()
        base_url = adapter.load_base_url()
    root = results / spec.id
    before = error_records(root)
    try:
        outcomes = run_experiment(
            spec,
            results,
            api_key=api_key,
            transport=transport,
            clock=clock,
            catalogue=prices,
            progress=_stderr_progress,
            base_url=base_url,
            model_build=model_build,
        )
    except Exception as error:
        stopped = stopped_run(root, error, before=before)
        if stopped is error:
            raise
        raise stopped from None
    return _summary(spec, results / spec.id, outcomes)
