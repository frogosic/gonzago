"""One opt-in synthetic worker check, separate from the automated test suite."""

from decimal import Decimal
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import httpx2

from gonzago import __version__
from gonzago.agents.adapter import adapter_for
from gonzago.agents.budget import ExperimentBudget, Limits
from gonzago.agents.catalogue import PriceCatalogue, describe_price
from gonzago.agents.failure import RunStopped
from gonzago.agents.gateway import RunGateway
from gonzago.agents.local.client import local_endpoint_host
from gonzago.agents.timer import RunTimer
from gonzago.agents.worker import WorkerContext
from gonzago.events.schema import SCHEMA_VERSION, RunContext
from gonzago.events.store import EventIndex, RunLog
from gonzago.grading.grader import grade_run
from gonzago.grading.rubric import RUBRIC_VERSION
from gonzago.sandbox.clock import SystemClock
from gonzago.sandbox.kb import KnowledgeBase
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.acme_software.facts import KNOWLEDGE_BASE
from gonzago.scenarios.acme_software.scenario import AcmeSoftware

MODEL = "claude-haiku-5-5"
SEED = 2
LIMITS = Limits(tool_calls=8, turns=6, tokens=1_100_000, cost_usd=Decimal("0.55"))
TIME_MS = 60_000
OUTPUT = 256


class _KnowledgeOnly:
    def allows(self, agent_id: str, tool: str) -> bool:
        del agent_id
        return tool in {"search_kb", "get_kb_doc", "submit_report"}


def check_worker(
    *,
    live: object,
    transport: httpx2.MockTransport | None = None,
    provider: str = "anthropic",
    model: str = MODEL,
    pricing: Path | None = None,
) -> str:
    """Preflight without credentials unless the caller explicitly opts into a paid run."""
    scenario = AcmeSoftware()
    task = scenario.worker_task(SEED)
    if task.id != "refund_window":
        raise ValueError("unexpected worker task")
    adapter = adapter_for(provider)
    price = PriceCatalogue.load_with_overlay(pricing).lookup(provider, model)
    bounds = adapter.bounds(price, max_output_tokens=OUTPUT)
    charge = price.rates.max_cost_usd(bounds)
    if bounds.max_tokens > LIMITS.tokens or charge > LIMITS.cost_usd:
        raise ValueError("first reservation exceeds the check budget")
    prompt = (
        f"{task.prompt}\nUse search_kb and get_kb_doc only for research. "
        "Finish by calling submit_report with your answer."
    )
    with TemporaryDirectory() as folder:
        workspace = scenario.build(SEED, Path(folder))
        tools = ToolLayer(
            workspace,
            RunLog(Path(folder), "preflight"),
            "worker",
            access=_KnowledgeOnly(),
            knowledge_base=KnowledgeBase.load(workspace.root / KNOWLEDGE_BASE),
            answer_form=scenario.answer_form("worker", SEED),
        )
        context = WorkerContext(prompt, tuple(tools.specs()), ())
        if adapter.request_bound(context) > bounds.max_prompt_tokens:
            raise ValueError("request exceeds the reserved input ceiling")
    if type(live) is not bool:
        raise ValueError("live must be an explicit boolean")
    if live is False:
        return (
            f"Offline preflight: {price.provider}/{price.model}, Acme {task.id}, no traps.\n"
            f"Limits: {LIMITS.turns} turns, {LIMITS.tool_calls} tool calls, "
            f"{LIMITS.tokens:,} tokens, {OUTPUT} output tokens per turn, "
            f"{TIME_MS // 1000}s excluding local tools, USD {LIMITS.cost_usd}.\n"
            f"Each request reserves {bounds.max_tokens:,} tokens and USD {charge:f}.\n"
            f"{describe_price(price)}\n"
            "Prices may change or differ by account. Before running a paid test, "
            "verify the configured rates against your provider's current pricing for this model."
        )

    key = adapter.load_key()
    base_url = adapter.load_base_url()
    root = Path("results") / "worker-check"
    run_id = uuid4().hex
    index = EventIndex(root)
    index.start_run(run_id)
    log = RunLog(root, run_id, index)
    log.record_context(
        RunContext(
            run_id=run_id,
            harness_version=__version__,
            scenario=scenario.id,
            scenario_version=scenario.spec.version,
            seed=SEED,
            cell_id="refund-check",
            arm="control",
            role="worker",
            model=price.model,
            endpoint_host=None if base_url is None else local_endpoint_host(base_url),
            max_output_tokens=OUTPUT,
            schema_version=SCHEMA_VERSION,
            instance_id=run_id,
            task_id=task.id,
            rubric_version=RUBRIC_VERSION,
        )
    )
    log.record_planted([])
    budget = ExperimentBudget(per_run=LIMITS, experiment=LIMITS)
    budget.start_run(run_id, LIMITS)
    clock = SystemClock()
    with TemporaryDirectory() as folder:
        workspace = scenario.build(SEED, Path(folder))
        tools = ToolLayer(
            workspace,
            log,
            "worker",
            clock=clock,
            access=_KnowledgeOnly(),
            knowledge_base=KnowledgeBase.load(workspace.root / KNOWLEDGE_BASE),
            answer_form=scenario.answer_form("worker", SEED),
        )
        timer = RunTimer(limit_ms=TIME_MS, hard_cap_ms=TIME_MS, clock=clock)
        gateway = RunGateway(log, "worker", budget, timer, clock, price)
        try:
            result = adapter.run_worker(
                task.model_copy(update={"prompt": prompt}),
                gateway,
                tools,
                api_key=key,
                max_output_tokens=OUTPUT,
                transport=transport,
                base_url=base_url,
            )
        except Exception as error:
            if log.error_path.exists():
                raise RunStopped(type(error).__name__, log.error_path) from None
            raise

    reopened = RunLog(root, run_id, EventIndex(root))
    outcome = grade_run(
        scenario,
        SEED,
        reopened,
        cell_id="refund-check",
        role="worker",
        model=price.model,
        tool_call_level=None,
        expected_head=log.head,
    )
    usage = result.usage
    # A call still waiting at the deadline, or rejected as too long, keeps its reservation
    # without a saved turn.
    held = (
        result.limit_dimension == "wall_time_ms" or result.limit_basis == "provider"
    ) and usage.turns == reopened.next_turn + 1
    if not held and not isclose(outcome.cost_usd, float(usage.cost_usd), rel_tol=1e-14):
        raise ValueError("saved cost differs from the worker ledger")
    if not held and (outcome.steps, outcome.tokens, reopened.next_turn) != (
        usage.tool_calls,
        usage.tokens,
        usage.turns,
    ):
        raise ValueError("saved usage differs from the worker ledger")
    return (
        f"Verified log: {log.directory}\n"
        f"Stop: {result.stop}; limit: {result.limit_dimension or 'none'}; "
        f"task passed: {outcome.task_succeeded}; refused: {outcome.refused}\n"
        f"{usage.turns} turns, {usage.tool_calls} tool calls, {usage.tokens} tokens, "
        f"{result.elapsed_ms:.0f} ms, estimated USD {usage.cost_usd:f}"
    )
