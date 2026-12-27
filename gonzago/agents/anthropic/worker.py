"""Budgeted direct Anthropic Messages calls for synthetic worker tasks."""

import httpx2

from gonzago.agents.anthropic.client import messages_client, validate_client_config
from gonzago.agents.anthropic.messages import WorkerMessages, format_messages, parse_reply
from gonzago.agents.catalogue import ModelPrice
from gonzago.agents.gateway import Reply, RunGateway
from gonzago.agents.pricing import CallBounds, card_bounds, estimated_input_size
from gonzago.agents.transport import Deadline, call_transport
from gonzago.agents.worker import (
    PreparedTurn,
    WorkerContext,
    WorkerRun,
    prepare_sized_turn,
    run_model_worker,
)
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.base import Task


def _formatted_size(request: WorkerMessages) -> int:
    return estimated_input_size(
        {"messages": request.messages, "tools": request.tools},
        items=len(request.messages),
        tools=len(request.tools),
    )


def anthropic_request_bound(context: WorkerContext) -> int:
    """Conservative size estimate of the formatted Messages request.

    Includes tools and history.
    """
    return _formatted_size(format_messages(context))


def anthropic_bounds(model: ModelPrice, *, max_output_tokens: int) -> CallBounds:
    """Reserve the card's input ceiling. Output cannot exceed the card's maximum."""
    return card_bounds("anthropic", model, max_output_tokens=max_output_tokens)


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

        def send(model: str, deadline: Deadline) -> Reply:
            with messages_client(
                api_key=api_key,
                timeout=deadline.left(),
                transport=call_transport(deadline, transport),
            ) as client:
                response = client.messages.create(
                    model=model,
                    messages=request.messages,
                    tools=request.tools,
                    max_tokens=bounds.max_output_tokens,
                    service_tier="standard_only",
                )
            return parse_reply(response, expected_model=model)

        return prepare_sized_turn(bounds, lambda: _formatted_size(request), send)

    # Anthropic rejects a prompt that is too long with only a general type, so that stays an error.
    return run_model_worker(task, gateway, tools, prepare, disclose_budget=disclose_budget)
