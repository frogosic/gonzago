"""Budgeted direct OpenAI Responses calls for synthetic worker tasks."""

import httpx2

from gonzago.agents.catalogue import ModelPrice
from gonzago.agents.gateway import Reply, RunGateway
from gonzago.agents.openai.client import responses_client, validate_client_config
from gonzago.agents.openai.messages import format_request, parse_reply
from gonzago.agents.pricing import CallBounds
from gonzago.agents.worker import PreparedTurn, WorkerContext, WorkerRun, run_model_worker
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.base import Task

# https://developers.openai.com/api/docs/models/gpt-6-luna
# Reserve the advertised 1,050,000-token context as input, separately from output.
_MODEL = "gpt-6-luna"
_INPUT_CEILING = 1_050_000
_MAX_OUTPUT = 128_000


def openai_bounds(model: ModelPrice, *, max_output_tokens: int) -> CallBounds:
    """Preflight the same uncached reservation used for every worker turn."""
    if model.provider != "openai" or model.model != _MODEL or model.source == "self-hosted":
        raise ValueError("expected direct OpenAI pricing for GPT-6 Luna")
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


def run_openai_worker(
    task: Task,
    gateway: RunGateway,
    tools: ToolLayer,
    *,
    api_key: str,
    max_output_tokens: int,
    disclose_budget: bool = False,
    transport: httpx2.MockTransport | None = None,
) -> WorkerRun:
    """Send only inside the gateway reservation. No stored state or prompt caching."""
    validate_client_config(api_key)
    bounds = openai_bounds(gateway.model, max_output_tokens=max_output_tokens)

    def prepare(context: WorkerContext) -> PreparedTurn:
        request = format_request(context)

        def send(model: str, timeout: float) -> Reply:
            with responses_client(api_key=api_key, timeout=timeout, transport=transport) as client:
                response = client.responses.create(
                    model=model,
                    input=request.input,
                    tools=request.tools,
                    max_output_tokens=bounds.max_output_tokens,
                    store=False,
                    service_tier="default",
                    prompt_cache_options={"mode": "explicit"},
                )
            return parse_reply(response, expected_model=model)

        return PreparedTurn(bounds, send)

    return run_model_worker(task, gateway, tools, prepare, disclose_budget=disclose_budget)
