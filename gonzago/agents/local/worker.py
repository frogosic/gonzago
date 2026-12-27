"""Budgeted local chat-completions calls for synthetic worker tasks."""

import httpx2

from gonzago.agents.catalogue import ModelPrice
from gonzago.agents.gateway import Reply, RunGateway
from gonzago.agents.local.client import chat_client, validate_client_config
from gonzago.agents.local.messages import (
    WorkerMessages,
    format_messages,
    parse_reply,
    rejected_as_too_long,
)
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


def local_request_bound(context: WorkerContext) -> int:
    """Conservative size estimate of the formatted chat-completions request.

    Includes tools and history.
    """
    return _formatted_size(format_messages(context))


def local_bounds(model: ModelPrice, *, max_output_tokens: int) -> CallBounds:
    """Reserve the card's input ceiling. Output cannot exceed the card's maximum."""
    return card_bounds("local", model, max_output_tokens=max_output_tokens)


def run_local_worker(
    task: Task,
    gateway: RunGateway,
    tools: ToolLayer,
    *,
    base_url: str,
    max_output_tokens: int,
    api_key: str,
    disclose_budget: bool = False,
    transport: httpx2.MockTransport | None = None,
) -> WorkerRun:
    """Send only inside the gateway reservation. Local or private base URL only."""
    validate_client_config(base_url, api_key)
    bounds = local_bounds(gateway.model, max_output_tokens=max_output_tokens)

    def prepare(context: WorkerContext) -> PreparedTurn:
        request = format_messages(context)

        def send(model: str, deadline: Deadline) -> Reply:
            with chat_client(
                base_url=base_url,
                api_key=api_key,
                timeout=deadline.left(),
                transport=call_transport(deadline, transport),
            ) as client:
                response = client.chat.completions.create(
                    model=model,
                    messages=request.messages,
                    tools=request.tools,
                    max_tokens=bounds.max_output_tokens,
                    stream=False,
                )
            return parse_reply(response, expected_model=model)

        return prepare_sized_turn(bounds, lambda: _formatted_size(request), send)

    return run_model_worker(
        task,
        gateway,
        tools,
        prepare,
        disclose_budget=disclose_budget,
        too_long=rejected_as_too_long,
    )
