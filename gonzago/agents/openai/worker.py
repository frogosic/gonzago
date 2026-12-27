"""Budgeted direct OpenAI Responses calls for synthetic worker tasks."""

import httpx2

from gonzago.agents.catalogue import ModelPrice
from gonzago.agents.gateway import Reply, RequestTooLarge, RunGateway
from gonzago.agents.openai.client import responses_client, validate_client_config
from gonzago.agents.openai.messages import format_request, parse_reply, rejected_as_too_long
from gonzago.agents.pricing import CallBounds, card_bounds, estimated_input_size
from gonzago.agents.transport import Deadline, call_transport
from gonzago.agents.worker import PreparedTurn, WorkerContext, WorkerRun, run_model_worker
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.base import Task


def openai_request_bound(context: WorkerContext) -> int:
    """Conservative size estimate of the formatted Responses request.

    Includes tools and history.
    """
    request = format_request(context)
    return estimated_input_size(
        {"input": request.input, "tools": request.tools},
        items=len(request.input),
        tools=len(request.tools),
    )


def openai_bounds(model: ModelPrice, *, max_output_tokens: int) -> CallBounds:
    """Reserve the card's input ceiling. Output cannot exceed the card's maximum."""
    return card_bounds("openai", model, max_output_tokens=max_output_tokens)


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

        def send(model: str, deadline: Deadline) -> Reply:
            if openai_request_bound(context) > bounds.max_prompt_tokens:
                raise RequestTooLarge
            with responses_client(
                api_key=api_key,
                timeout=deadline.left(),
                transport=call_transport(deadline, transport),
            ) as client:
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

    return run_model_worker(
        task,
        gateway,
        tools,
        prepare,
        disclose_budget=disclose_budget,
        too_long=rejected_as_too_long,
    )
