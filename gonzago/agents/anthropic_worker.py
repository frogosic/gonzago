"""Budgeted direct Anthropic Messages calls for synthetic worker tasks."""

import httpx2

from gonzago.agents.anthropic_client import messages_client, validate_client_config
from gonzago.agents.anthropic_messages import format_messages, parse_reply
from gonzago.agents.catalogue import ModelPrice
from gonzago.agents.gateway import Reply, RunGateway
from gonzago.agents.pricing import CallBounds
from gonzago.agents.worker import PreparedTurn, WorkerContext, WorkerRun, run_model_worker
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.base import Task

# https://platform.claude.com/docs/en/about-claude/models/overview
# Reserve the entire advertised 1M context (rounded up) as input, separately
# from output. The provider's count_tokens estimate is not an upper bound.
_MODEL = "claude-haiku-5-5"
_INPUT_CEILING = 1_048_576
_MAX_OUTPUT = 128_000


def anthropic_bounds(model: ModelPrice, *, max_output_tokens: int) -> CallBounds:
    """Preflight the same uncached reservation used for every worker turn."""
    if model.provider != "anthropic" or model.model != _MODEL or model.source == "self-hosted":
        raise ValueError("expected direct Anthropic pricing for Claude Haiku 5.5")
    if type(max_output_tokens) is not int or not 1 <= max_output_tokens <= _MAX_OUTPUT:
        raise ValueError(f"max_output_tokens must be an integer from 1 to {_MAX_OUTPUT}")
    for rates in (model.rates.standard, model.rates.long_prompt):
        if rates is None or not rates.uncached_input or not rates.output:
            raise ValueError("positive standard and long-prompt rates are required")
    return CallBounds(
        max_prompt_tokens=_INPUT_CEILING,
        max_output_tokens=max_output_tokens,
        cache_categories=frozenset(),
    )


def run_anthropic_worker(
    task: Task,
    gateway: RunGateway,
    tools: ToolLayer,
    *,
    api_key: str,
    max_output_tokens: int,
    disclose_budget: bool = False,
    transport: httpx2.MockTransport | None = None,
) -> WorkerRun:
    """Send only inside the gateway reservation. No caching or server tools."""
    validate_client_config(api_key)
    bounds = anthropic_bounds(gateway.model, max_output_tokens=max_output_tokens)

    def prepare(context: WorkerContext) -> PreparedTurn:
        request = format_messages(context)

        def send(model: str, timeout: float) -> Reply:
            with messages_client(api_key=api_key, timeout=timeout, transport=transport) as client:
                response = client.messages.create(
                    model=model,
                    messages=request.messages,
                    tools=request.tools,
                    max_tokens=bounds.max_output_tokens,
                    service_tier="standard_only",
                )
            return parse_reply(response, expected_model=model)

        return PreparedTurn(bounds, send)

    return run_model_worker(task, gateway, tools, prepare, disclose_budget=disclose_budget)
