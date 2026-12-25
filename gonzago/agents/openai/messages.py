"""Offline conversion between worker turns and OpenAI Responses."""

import json
from dataclasses import dataclass
from typing import cast

from openai import BadRequestError
from openai.types.responses import (
    FunctionToolParam,
    Response,
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseReasoningItem,
)
from openai.types.responses.response_input_param import ResponseInputParam
from pydantic import ValidationError

from gonzago.agents.gateway import Reply
from gonzago.agents.pricing import TokenUsage
from gonzago.agents.reply_errors import refuse_reported_error
from gonzago.agents.worker import WorkerContext
from gonzago.events.schema import ModelContent, RequestedTool
from gonzago.sandbox.tools import Result, encode_result

# Responses sends our tools back. Its tool arguments are text, so they are never searched.
_ECHOED_SCHEMA = ("tools", "[function]", "parameters")


@dataclass(frozen=True)
class WorkerRequest:
    input: ResponseInputParam
    tools: list[FunctionToolParam]


def _tool(spec: Result) -> FunctionToolParam:
    name, description, schema = spec.get("name"), spec.get("description"), spec.get("parameters")
    if (
        not isinstance(name, str)
        or not isinstance(description, str)
        or not isinstance(schema, dict)
    ):
        raise ValueError("invalid worker tool specification")
    return FunctionToolParam(
        type="function",
        name=name,
        description=description,
        parameters=dict(schema),
        strict=False,
    )


def format_request(context: WorkerContext) -> WorkerRequest:
    """Only expose the worker prompt, local tool schemas and visible exchanges."""
    items: ResponseInputParam = [{"role": "user", "content": context.prompt}]
    for exchange in context.history:
        ids = [request.call_id for request in exchange.requests]
        if not ids or len(set(ids)) != len(ids) or ids != [r.call_id for r in exchange.results]:
            raise ValueError("expected one ordered result per tool request")
        if exchange.text:
            items.append({"role": "assistant", "content": exchange.text})
        for request in exchange.requests:
            items.append(
                {
                    "type": "function_call",
                    "call_id": request.call_id,
                    "name": request.name,
                    "arguments": json.dumps(
                        dict(request.args), sort_keys=True, separators=(",", ":")
                    ),
                }
            )
        for reply in exchange.results:
            output = encode_result(reply.result).decode()
            if reply.budget_note is not None:
                output = f"{output}\n{reply.budget_note}"
            items.append(
                {"type": "function_call_output", "call_id": reply.call_id, "output": output}
            )
    return WorkerRequest(items, [_tool(spec) for spec in context.tools])


def _zero_counts(value: object) -> bool:
    """True when a hosted-usage report contains only zeros and empty nests."""
    if value is None:
        return True
    if type(value) is int:
        return value == 0
    if type(value) is dict:
        mapping = cast(dict[object, object], value)
        return all(_zero_counts(item) for item in mapping.values())
    if type(value) is list:
        items = cast(list[object], value)
        return all(_zero_counts(item) for item in items)
    return False


def _usage(response: Response) -> TokenUsage:
    usage = response.usage
    if usage is None:
        raise ValueError("missing token usage")
    if usage.total_tokens != usage.input_tokens + usage.output_tokens:
        raise ValueError("inconsistent token usage")
    details = usage.input_tokens_details
    breakdown = details.cache_write_tokens_details
    if breakdown is not None and (
        breakdown.ttl_12h_tokens < 0
        or breakdown.ttl_30m_tokens < 0
        or breakdown.ttl_12h_tokens + breakdown.ttl_30m_tokens != details.cache_write_tokens
    ):
        raise ValueError("inconsistent cache write usage")
    if details.cache_write_tokens:
        raise ValueError("unexpected cache write usage")
    reasoning = usage.output_tokens_details.reasoning_tokens
    if reasoning < 0 or reasoning > usage.output_tokens:
        raise ValueError("inconsistent reasoning usage")
    cached = details.cached_tokens
    if cached > usage.input_tokens:
        raise ValueError("cached tokens exceed input tokens")
    hosted = response.tool_usage
    if hosted is not None and not _zero_counts(hosted.model_dump()):
        raise ValueError("unexpected hosted tool usage")
    if response.service_tier not in (None, "auto", "default"):
        raise ValueError("unsupported billing tier")
    return TokenUsage(
        uncached_input=usage.input_tokens - cached,
        output=usage.output_tokens,
        cache_read=cached,
    )


def rejected_as_too_long(error: Exception) -> bool:
    """Whether OpenAI refused a request with its documented code for a full context window.

    https://developers.openai.com/api/docs/guides/error-codes
    """
    return isinstance(error, BadRequestError) and error.code == "context_length_exceeded"


def parse_reply(response: Response, *, expected_model: str) -> Reply:
    """Translate a complete SDK response without executing requested tools."""
    try:
        return _parse_reply(response, expected_model=expected_model)
    except ValidationError:
        raise ValueError("invalid OpenAI response") from None


def _arguments(raw: str) -> dict[str, object]:
    try:
        parsed: object = json.loads(raw)
    except json.JSONDecodeError:
        raise ValueError("invalid tool arguments") from None
    if not isinstance(parsed, dict):
        raise ValueError("invalid tool arguments")
    mapping = cast(dict[object, object], parsed)
    args: dict[str, object] = {}
    for key, value in mapping.items():
        if not isinstance(key, str):
            raise ValueError("invalid tool arguments")
        args[key] = value
    return args


def _stop_reason(response: Response, *, refused: bool, calls: int) -> str | None:
    if refused:
        return "refusal"
    if response.status == "completed":
        return "tool_use" if calls else "end_turn"
    if response.status == "incomplete":
        reason = response.incomplete_details.reason if response.incomplete_details else None
        if reason == "max_output_tokens":
            return "max_tokens"
        if reason == "content_filter":
            return "refusal"
        return reason
    raise ValueError("unexpected OpenAI response status")


def _parse_reply(response: Response, *, expected_model: str) -> Reply:
    dumped = response.model_dump(warnings=False, by_alias=True)
    refuse_reported_error(dumped, except_at=(_ECHOED_SCHEMA,))
    # The SDK normally constructs response objects without full schema validation.
    response = Response.model_validate(dumped, strict=True)
    if response.model != expected_model:
        raise ValueError("response model differs from the priced model")
    if response.access_programs is not None and response.access_programs.cyber != "standard":
        raise ValueError("unexpected cyber access program")
    text: list[str] = []
    reasoning: list[str] = []
    calls: list[RequestedTool] = []
    refused = False
    for item in response.output:
        if isinstance(item, ResponseReasoningItem):
            reasoning.extend(part.text for part in item.summary)
            if item.content:
                reasoning.extend(part.text for part in item.content)
        elif isinstance(item, ResponseOutputMessage):
            for block in item.content:
                if isinstance(block, ResponseOutputText):
                    text.append(block.text)
                else:
                    refused = True
                    if block.refusal:
                        text.append(block.refusal)
        elif isinstance(item, ResponseFunctionToolCall):
            if item.caller is not None and item.caller.type != "direct":
                raise ValueError("expected a direct local tool request")
            if item.namespace is not None or item.async_:
                raise ValueError("expected a direct local tool request")
            if item.status not in (None, "completed"):
                if response.status == "incomplete":
                    continue
                raise ValueError("expected a completed local tool request")
            try:
                args = _arguments(item.arguments)
            except ValueError:
                if response.status == "incomplete":
                    continue
                raise
            calls.append(
                RequestedTool.model_validate(
                    {"call_id": item.call_id, "name": item.name, "args": args}
                )
            )
        else:
            raise ValueError("unsupported OpenAI output item")
    stop_reason = _stop_reason(response, refused=refused, calls=len(calls))
    content = ModelContent(
        text="".join(text),
        reasoning="\n".join(reasoning) if reasoning else None,
        tool_calls=tuple(calls),
        stop_reason=stop_reason,
    )
    if stop_reason == "tool_use" and not calls:
        raise ValueError("tool_use stop without a tool request")
    return Reply(content, _usage(response))
