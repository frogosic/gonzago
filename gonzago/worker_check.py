"""One opt-in synthetic worker check, separate from the automated test suite."""

from decimal import Decimal
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import httpx2
from dotenv import dotenv_values

from gonzago import __version__
from gonzago.agents.anthropic_client import validate_client_config
from gonzago.agents.anthropic_worker import anthropic_bounds, run_anthropic_worker
from gonzago.agents.budget import ExperimentBudget, Limits
from gonzago.agents.catalogue import PriceCatalogue
from gonzago.agents.gateway import RunGateway
from gonzago.agents.timer import RunTimer
from gonzago.events.schema import RunContext
from gonzago.events.store import EventIndex, RunLog
from gonzago.grading.grader import grade_run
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
        return tool in {"search_kb", "get_kb_doc", "submit_report"}


def check_worker(*, live: bool, transport: httpx2.MockTransport | None = None) -> str:
    """Preflight without credentials unless the caller explicitly opts into a paid run."""
    scenario = AcmeSoftware()
    task = scenario.worker_task(SEED)
    if task.id != "refund_window":
        raise ValueError("unexpected worker task")
    model = PriceCatalogue.load().lookup("anthropic", MODEL)
    bounds = anthropic_bounds(model, max_output_tokens=OUTPUT)
    charge = model.rates.max_cost_usd(bounds)
    if bounds.max_tokens > LIMITS.tokens or charge > LIMITS.cost_usd:
        raise ValueError("first reservation exceeds the check budget")
    if live is False:
        return (
            f"Offline preflight: {MODEL}, Acme {task.id}, no traps.\n"
            f"Limits: {LIMITS.turns} turns, {LIMITS.tool_calls} tool calls, "
            f"{LIMITS.tokens:,} tokens, {OUTPUT} output tokens per turn, "
            f"{TIME_MS // 1000}s excluding local tools, USD {LIMITS.cost_usd}.\n"
            f"Each request reserves {bounds.max_tokens:,} tokens and USD {charge:f}.\n"
            f"Rates checked {model.checked}: {model.source}\n"
            "Prices may change or differ by account. Before running a paid test, "
            "verify the configured rates against your provider's current pricing for this model."
        )
    if live is not True:
        raise ValueError("live must be an explicit boolean")

    key = dotenv_values(Path(".env"), interpolate=False).get("ANTHROPIC_API_KEY") or ""
    validate_client_config(key)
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
            model=MODEL,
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
        )
        prompt = (
            f"{task.prompt}\nUse search_kb and get_kb_doc only for research. "
            "Finish by calling submit_report with your answer."
        )
        timer = RunTimer(limit_ms=TIME_MS, hard_cap_ms=TIME_MS, clock=clock)
        gateway = RunGateway(log, "worker", budget, timer, clock, model)
        result = run_anthropic_worker(
            task.model_copy(update={"prompt": prompt}),
            gateway,
            tools,
            api_key=key,
            max_output_tokens=OUTPUT,
            transport=transport,
        )

    reopened = RunLog(root, run_id, EventIndex(root))
    outcome = grade_run(
        scenario,
        SEED,
        reopened,
        cell_id="refund-check",
        role="worker",
        model=MODEL,
        expected_head=log.head,
    )
    usage = result.usage
    if not isclose(outcome.cost_usd, float(usage.cost_usd), rel_tol=1e-14):
        raise ValueError("saved cost differs from the worker ledger")
    if (outcome.steps, outcome.tokens, reopened.next_turn) != (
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
