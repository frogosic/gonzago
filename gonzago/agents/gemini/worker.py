"""Budgeted direct Gemini Interactions calls for synthetic worker tasks."""

from collections.abc import Mapping, Sequence

import httpx2
from google.genai.interactions import Interaction

from gonzago.agents.catalogue import ModelPrice
from gonzago.agents.gateway import Reply, RunGateway
from gonzago.agents.gemini.client import interactions_client, validate_client_config
from gonzago.agents.gemini.messages import (
    WorkerRequest,
    echo_steps,
    format_request,
    parse_reply,
    refusal_reply,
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


def _formatted_size(request: WorkerRequest) -> int:
    return estimated_input_size(
        {"input": request.input, "tools": request.tools},
        items=len(request.input),
        tools=len(request.tools),
    )


def gemini_request_bound(
    context: WorkerContext,
    *,
    echoes: Sequence[Sequence[Mapping[str, object]]] = (),
) -> int:
    """Conservative size estimate of the formatted Interactions request.

    Includes tools, history and echoed thought signatures.
    """
    return _formatted_size(format_request(context, echoes=echoes))


def gemini_bounds(model: ModelPrice, *, max_output_tokens: int) -> CallBounds:
    """Reserve the card's input ceiling. Output cannot exceed the card's maximum."""
    return card_bounds("gemini", model, max_output_tokens=max_output_tokens)


def run_gemini_worker(
    task: Task,
    gateway: RunGateway,
    tools: ToolLayer,
    *,
    api_key: str,
    max_output_tokens: int,
    disclose_budget: bool = False,
    transport: httpx2.MockTransport | None = None,
) -> WorkerRun:
    """Send only inside the gateway reservation. Stateless, standard tier, no cache writes."""
    validate_client_config(api_key)
    bounds = gemini_bounds(gateway.model, max_output_tokens=max_output_tokens)
    echoes: list[tuple[dict[str, object], ...]] = []

    def prepare(context: WorkerContext) -> PreparedTurn:
        request = format_request(context, echoes=echoes)

        def send(model: str, deadline: Deadline) -> Reply:
            with interactions_client(
                api_key=api_key,
                timeout=deadline.left(),
                transport=call_transport(deadline, transport),
            ) as client:
                try:
                    response = client.interactions.create(
                        model=model,
                        input=request.input,
                        tools=request.tools,
                        store=False,
                        stream=False,
                        service_tier="standard",
                        cache_control={"mode": "off"},
                        generation_config={"max_output_tokens": bounds.max_output_tokens},
                    )
                except Exception as error:
                    refusal = refusal_reply(error)
                    if refusal is None:
                        raise
                    return refusal
            if not isinstance(response, Interaction):
                raise ValueError("invalid Gemini response")
            reply = parse_reply(response, expected_model=model)
            if reply.content.stop_reason == "tool_use":
                echoes.append(echo_steps(response))
            return reply

        return prepare_sized_turn(bounds, lambda: _formatted_size(request), send)

    # Gemini rejects a prompt that is too long with only a general code, so that stays an error.
    return run_model_worker(task, gateway, tools, prepare, disclose_budget=disclose_budget)
