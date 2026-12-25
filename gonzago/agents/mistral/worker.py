"""Budgeted direct Mistral chat-completions calls for synthetic worker tasks."""

import httpx2

from gonzago.agents.catalogue import ModelPrice
from gonzago.agents.gateway import Reply, RequestTooLarge, RunGateway
from gonzago.agents.mistral.client import chat_client, validate_client_config
from gonzago.agents.mistral.messages import format_messages, parse_reply, rejected_as_too_long
from gonzago.agents.pricing import CallBounds, estimated_input_size
from gonzago.agents.transport import Deadline, call_transport
from gonzago.agents.worker import PreparedTurn, WorkerContext, WorkerRun, run_model_worker
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.base import Task


def mistral_request_bound(context: WorkerContext) -> int:
    """Conservative size estimate of the formatted chat-completions request.

    Includes tools and history.
    """
    request = format_messages(context)
    return estimated_input_size(
        {"messages": request.messages, "tools": request.tools},
        items=len(request.messages),
        tools=len(request.tools),
    )


def mistral_bounds(model: ModelPrice, *, max_output_tokens: int) -> CallBounds:
    """Reserve the card's input ceiling. Output cannot exceed the card's maximum."""
    ceiling, maximum = model.input_ceiling, model.max_output
    if model.provider != "mistral" or model.source == "self-hosted":
        raise ValueError("expected direct Mistral pricing")
    if ceiling is None or maximum is None:
        raise ValueError("a model card needs an input ceiling and a maximum output")
    if type(max_output_tokens) is not int or not 1 <= max_output_tokens <= maximum:
        raise ValueError(f"max_output_tokens must be an integer from 1 to {maximum}")
    tiers = [model.rates.standard]
    if model.rates.long_prompt is not None:
        tiers.append(model.rates.long_prompt)
    if any(not tier.uncached_input or not tier.output for tier in tiers):
        raise ValueError("positive input and output rates are required")
    if any(tier.cache_read is None for tier in tiers):
        raise ValueError("missing rate for cache_read")
    return CallBounds(
        max_prompt_tokens=ceiling,
        max_output_tokens=max_output_tokens,
        cache_categories=frozenset({"cache_read"}),
    )


def run_mistral_worker(
    task: Task,
    gateway: RunGateway,
    tools: ToolLayer,
    *,
    api_key: str,
    max_output_tokens: int,
    disclose_budget: bool = False,
    transport: httpx2.MockTransport | None = None,
) -> WorkerRun:
    """Send only inside the gateway reservation. Standard tier, no prompt cache key."""
    validate_client_config(api_key)
    bounds = mistral_bounds(gateway.model, max_output_tokens=max_output_tokens)

    def prepare(context: WorkerContext) -> PreparedTurn:
        request = format_messages(context)

        def send(model: str, deadline: Deadline) -> Reply:
            if mistral_request_bound(context) > bounds.max_prompt_tokens:
                raise RequestTooLarge
            with chat_client(
                api_key=api_key,
                timeout=deadline.left(),
                transport=call_transport(deadline, transport),
            ) as client:
                response = client.chat.complete(
                    model=model,
                    messages=request.messages,
                    tools=request.tools,
                    max_tokens=bounds.max_output_tokens,
                    stream=False,
                    service_tier="standard_only",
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
