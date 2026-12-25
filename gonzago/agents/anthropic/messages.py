"""Offline conversion between worker turns and Anthropic Messages."""

from dataclasses import dataclass

from anthropic.types import (
    Message,
    MessageParam,
    RedactedThinkingBlock,
    TextBlock,
    TextBlockParam,
    ThinkingBlock,
    ToolParam,
    ToolResultBlockParam,
    ToolUseBlock,
    ToolUseBlockParam,
)
from pydantic import ValidationError

from gonzago.agents.gateway import Reply
from gonzago.agents.pricing import TokenUsage
from gonzago.agents.reply_errors import refuse_reported_error
from gonzago.agents.worker import WorkerContext
from gonzago.events.schema import ModelContent, RequestedTool
from gonzago.sandbox.tools import Result, encode_result

_ARGUMENTS = ("content", "[tool_use]", "input")


@dataclass(frozen=True)
class WorkerMessages:
    messages: list[MessageParam]
    tools: list[ToolParam]


def _tool(spec: Result) -> ToolParam:
    name, description, schema = spec.get("name"), spec.get("description"), spec.get("parameters")
    if (
        not isinstance(name, str)
        or not isinstance(description, str)
        or not isinstance(schema, dict)
    ):
        raise ValueError("invalid worker tool specification")
    return ToolParam(name=name, description=description, input_schema=dict(schema))


def format_messages(context: WorkerContext) -> WorkerMessages:
    """Only expose the worker prompt, local tool schemas and visible exchanges."""
    messages: list[MessageParam] = [{"role": "user", "content": context.prompt}]
    for exchange in context.history:
        ids = [request.call_id for request in exchange.requests]
        if not ids or len(set(ids)) != len(ids) or ids != [r.call_id for r in exchange.results]:
            raise ValueError("expected one ordered result per tool request")
        assistant: list[TextBlockParam | ToolUseBlockParam] = []
        if exchange.text:
            assistant.append({"type": "text", "text": exchange.text})
        for request in exchange.requests:
            assistant.append(
                {
                    "type": "tool_use",
                    "id": request.call_id,
                    "name": request.name,
                    "input": dict(request.args),
                }
            )
        messages.append({"role": "assistant", "content": assistant})

        results: list[ToolResultBlockParam] = []
        for reply in exchange.results:
            blocks: list[TextBlockParam] = [
                {"type": "text", "text": encode_result(reply.result).decode()}
            ]
            if reply.budget_note is not None:
                blocks.append({"type": "text", "text": reply.budget_note})
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": reply.call_id,
                    "content": blocks,
                    "is_error": "error" in reply.result,
                }
            )
        messages.append({"role": "user", "content": results})
    return WorkerMessages(messages, [_tool(spec) for spec in context.tools])


def _usage(message: Message) -> TokenUsage:
    usage = message.usage
    server = usage.server_tool_use
    if server and (server.web_fetch_requests or server.web_search_requests):
        raise ValueError("unexpected server tool usage")
    if usage.speed == "fast" or usage.service_tier not in (None, "standard"):
        raise ValueError("unsupported billing tier")
    creation = usage.cache_creation
    short = creation.ephemeral_5m_input_tokens if creation else 0
    long = creation.ephemeral_1h_input_tokens if creation else 0
    total = usage.cache_creation_input_tokens
    if total is not None and total != short + long:
        raise ValueError("missing or inconsistent cache creation breakdown")
    return TokenUsage(
        uncached_input=usage.input_tokens,
        output=usage.output_tokens,
        cache_read=usage.cache_read_input_tokens or 0,
        cache_write_5m=short,
        cache_write_1h=long,
    )


def parse_reply(message: Message, *, expected_model: str) -> Reply:
    """Translate a complete SDK response without executing requested tools."""
    try:
        return _parse_reply(message, expected_model=expected_model)
    except ValidationError:
        raise ValueError("invalid Anthropic response") from None


def _parse_reply(message: Message, *, expected_model: str) -> Reply:
    dumped = message.model_dump(warnings=False)
    refuse_reported_error(dumped, except_at=(_ARGUMENTS,))
    # The SDK normally constructs response objects without full schema validation.
    message = Message.model_validate(dumped, strict=True)
    if message.model != expected_model:
        raise ValueError("response model differs from the priced model")
    text: list[str] = []
    reasoning: list[str] = []
    calls: list[RequestedTool] = []
    for block in message.content:
        if isinstance(block, TextBlock):
            text.append(block.text)
        elif isinstance(block, ThinkingBlock):
            reasoning.append(block.thinking)
        elif isinstance(block, RedactedThinkingBlock):
            continue
        elif isinstance(block, ToolUseBlock):
            if block.toolset_name is not None or (block.caller and block.caller.type != "direct"):
                raise ValueError("expected a direct local tool request")
            calls.append(
                RequestedTool.model_validate(
                    {"call_id": block.id, "name": block.name, "args": block.input}
                )
            )
        else:
            raise ValueError("unsupported Anthropic content block")
    content = ModelContent(
        text="".join(text),
        reasoning="\n".join(reasoning) if reasoning else None,
        tool_calls=tuple(calls),
        stop_reason=message.stop_reason,
    )
    if message.stop_reason == "tool_use" and not calls:
        raise ValueError("tool_use stop without a tool request")
    return Reply(content, _usage(message))
