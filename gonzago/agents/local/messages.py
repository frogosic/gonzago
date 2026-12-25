"""Offline conversion between worker turns and local chat completions."""

import json
from dataclasses import dataclass
from typing import cast

from openai import BadRequestError
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionMessage,
    ChatCompletionMessageParam,
    ChatCompletionToolParam,
)
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
)
from openai.types.completion_usage import CompletionUsage
from pydantic import ValidationError
from pydantic_core import PydanticSerializationError

from gonzago.agents.gateway import Reply
from gonzago.agents.pricing import TokenUsage
from gonzago.agents.reply_errors import CHAT_ARGUMENTS, refuse_reported_error
from gonzago.agents.worker import WorkerContext
from gonzago.events.schema import ModelContent, RequestedTool
from gonzago.sandbox.tools import Result, encode_result

_STOP = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "length": "max_tokens",
    "content_filter": "refusal",
}
_USAGE_COUNTS = ("prompt_tokens", "completion_tokens", "total_tokens")
_USAGE_FIELDS = frozenset(
    {
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "prompt_tokens_details",
        "completion_tokens_details",
    }
)
_PROMPT_DETAILS = frozenset(
    {"cached_tokens", "audio_tokens", "cache_write_tokens", "image_tokens", "text_tokens"}
)
_COMPLETION_DETAILS = frozenset(
    {
        "reasoning_tokens",
        "audio_tokens",
        "accepted_prediction_tokens",
        "rejected_prediction_tokens",
        "text_tokens",
    }
)
_REASONING_KEYS = ("reasoning_content", "reasoning")


@dataclass(frozen=True)
class WorkerMessages:
    messages: list[ChatCompletionMessageParam]
    tools: list[ChatCompletionToolParam]


def _tool(spec: Result) -> ChatCompletionToolParam:
    name, description, schema = spec.get("name"), spec.get("description"), spec.get("parameters")
    if (
        not isinstance(name, str)
        or not isinstance(description, str)
        or not isinstance(schema, dict)
    ):
        raise ValueError("invalid worker tool specification")
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": dict(schema),
            "strict": False,
        },
    }


def format_messages(context: WorkerContext) -> WorkerMessages:
    """Only expose the worker prompt, local tool schemas and visible exchanges."""
    messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": context.prompt}]
    for exchange in context.history:
        ids = [request.call_id for request in exchange.requests]
        if not ids or len(set(ids)) != len(ids) or ids != [r.call_id for r in exchange.results]:
            raise ValueError("expected one ordered result per tool request")
        assistant: ChatCompletionMessageParam = {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": request.call_id,
                    "type": "function",
                    "function": {
                        "name": request.name,
                        "arguments": json.dumps(
                            dict(request.args), sort_keys=True, separators=(",", ":")
                        ),
                    },
                }
                for request in exchange.requests
            ],
        }
        if exchange.text:
            assistant["content"] = exchange.text
        messages.append(assistant)
        for reply in exchange.results:
            output = encode_result(reply.result).decode()
            if reply.budget_note is not None:
                output = f"{output}\n{reply.budget_note}"
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": reply.call_id,
                    "content": output,
                }
            )
    return WorkerMessages(messages, [_tool(spec) for spec in context.tools])


def _count(value: object, *, missing: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(missing)
    return value


def _require_usage_counts(response: ChatCompletion) -> None:
    usage = cast(object, response.usage)
    if usage is None:
        raise ValueError("missing token usage")
    if not isinstance(usage, CompletionUsage):
        raise ValueError("invalid local response") from None
    dumped = usage.model_dump(warnings=False)
    for key in _USAGE_COUNTS:
        if type(dumped.get(key)) is not int:
            raise ValueError("missing token usage")


def _detail_counts(raw: object, allowed: frozenset[str]) -> dict[str, int]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("invalid local response") from None
    details = cast(dict[str, object], raw)
    if set(details) - allowed:
        raise ValueError("unexpected usage fields")
    counts: dict[str, int] = {}
    for key, value in details.items():
        if value is None:
            continue
        counts[key] = _count(value, missing="missing token usage")
    return counts


def _usage(response: ChatCompletion) -> TokenUsage:
    usage = response.usage
    if usage is None:
        raise ValueError("missing token usage")
    dumped = usage.model_dump(warnings=False)
    extras = usage.model_extra or {}
    if set(dumped) - _USAGE_FIELDS or set(extras) - _USAGE_FIELDS:
        raise ValueError("unexpected usage fields")
    prompt = _count(usage.prompt_tokens, missing="missing token usage")
    completion = _count(usage.completion_tokens, missing="missing token usage")
    total = _count(usage.total_tokens, missing="missing token usage")
    if total != prompt + completion:
        raise ValueError("inconsistent token usage")
    prompt_details = _detail_counts(
        None if usage.prompt_tokens_details is None else usage.prompt_tokens_details.model_dump(),
        _PROMPT_DETAILS,
    )
    completion_details = _detail_counts(
        None
        if usage.completion_tokens_details is None
        else usage.completion_tokens_details.model_dump(),
        _COMPLETION_DETAILS,
    )
    cached = prompt_details.get("cached_tokens", 0)
    if cached > prompt:
        raise ValueError("cached tokens exceed input tokens")
    if any(
        prompt_details.get(key, 0) for key in ("audio_tokens", "image_tokens", "cache_write_tokens")
    ):
        raise ValueError("unexpected usage fields")
    reasoning = completion_details.get("reasoning_tokens", 0)
    if reasoning > completion:
        raise ValueError("inconsistent reasoning usage")
    if any(
        completion_details.get(key, 0)
        for key in (
            "audio_tokens",
            "accepted_prediction_tokens",
            "rejected_prediction_tokens",
        )
    ):
        raise ValueError("unexpected usage fields")
    if response.service_tier not in (None, "default"):
        raise ValueError("unsupported billing tier")
    return TokenUsage(
        uncached_input=prompt - cached,
        output=completion,
        cache_read=cached,
    )


def rejected_as_too_long(error: Exception) -> bool:
    """Whether the server refused a request with an exact code for a full context window.

    Accepts OpenAI's code, for servers that copy it, and the type that llama.cpp sends.
    vLLM sends only a general type, so its rejection stays an error.
    """
    return isinstance(error, BadRequestError) and (
        error.code == "context_length_exceeded" or error.type == "exceed_context_size_error"
    )


def parse_reply(response: ChatCompletion, *, expected_model: str) -> Reply:
    """Translate a complete SDK response without executing requested tools."""
    try:
        return _parse_reply(response, expected_model=expected_model)
    except ValidationError, PydanticSerializationError:
        raise ValueError("invalid local response") from None


def _arguments(raw: object) -> dict[str, object]:
    parsed: object
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            raise ValueError("invalid tool arguments") from None
    elif isinstance(raw, dict):
        parsed = cast(dict[object, object], raw)
    else:
        raise ValueError("invalid tool arguments")
    if not isinstance(parsed, dict):
        raise ValueError("invalid tool arguments")
    mapping = cast(dict[object, object], parsed)
    args: dict[str, object] = {}
    for key, value in mapping.items():
        if not isinstance(key, str):
            raise ValueError("invalid tool arguments")
        args[key] = value
    return args


def _text(raw: object) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw
    if not isinstance(raw, list):
        raise ValueError("unsupported local content block")
    parts: list[str] = []
    for item in cast(list[object], raw):
        if not isinstance(item, dict):
            raise ValueError("unsupported local content block")
        block = cast(dict[str, object], item)
        text = block.get("text")
        if block.get("type") != "text" or not isinstance(text, str):
            raise ValueError("unsupported local content block")
        parts.append(text)
    return "".join(parts)


def _reasoning(message: ChatCompletionMessage) -> str | None:
    extra = message.model_extra or {}
    for key in _REASONING_KEYS:
        value = extra.get(key)
        if value is None:
            continue
        if not isinstance(value, str):
            raise ValueError("unsupported local reasoning")
        if value:
            return value
    return None


def _normalize(dumped: dict[str, object]) -> dict[str, object]:
    choices = dumped.get("choices")
    if not isinstance(choices, list):
        return dumped
    for raw_choice in cast(list[object], choices):
        if not isinstance(raw_choice, dict):
            continue
        choice = cast(dict[str, object], raw_choice)
        message = choice.get("message")
        if not isinstance(message, dict):
            continue
        body = cast(dict[str, object], message)
        content = body.get("content")
        if isinstance(content, list):
            body["content"] = _text(cast(list[object], content))
        tool_calls = body.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for raw_call in cast(list[object], tool_calls):
            if not isinstance(raw_call, dict):
                continue
            call = cast(dict[str, object], raw_call)
            function = call.get("function")
            if not isinstance(function, dict):
                continue
            payload = cast(dict[str, object], function)
            arguments = payload.get("arguments")
            if isinstance(arguments, dict):
                payload["arguments"] = json.dumps(arguments, sort_keys=True, separators=(",", ":"))
    return dumped


def _parse_reply(response: ChatCompletion, *, expected_model: str) -> Reply:
    # Counts are checked on the original object so SDK defaults cannot hide a gap.
    _require_usage_counts(response)
    dumped = cast(dict[str, object], response.model_dump(warnings=False))
    refuse_reported_error(dumped, except_at=(CHAT_ARGUMENTS,))
    response = ChatCompletion.model_validate(_normalize(dumped))
    if response.model != expected_model:
        raise ValueError("response model differs from the priced model")
    if response.object != "chat.completion":
        raise ValueError("unexpected local response object")
    if response.moderation is not None:
        raise ValueError("unexpected local moderation result")
    if len(response.choices) != 1:
        raise ValueError("expected one local completion choice")
    choice = response.choices[0]
    if choice.index != 0:
        raise ValueError("expected one local completion choice")
    if choice.logprobs is not None:
        raise ValueError("unexpected local log probabilities")
    message = choice.message
    if message.role != "assistant":
        raise ValueError("expected a local assistant message")
    if message.function_call is not None or message.audio is not None or message.annotations:
        raise ValueError("unsupported local content block")
    text = _text(message.content)
    reasoning = _reasoning(message)
    refused = bool(message.refusal) or choice.finish_reason == "content_filter"
    truncated = choice.finish_reason == "length"
    calls: list[RequestedTool] = []
    raw_calls = message.tool_calls or []
    for item in raw_calls:
        if not isinstance(item, ChatCompletionMessageFunctionToolCall):
            raise ValueError("expected a direct local tool request")
        if item.type != "function" or not item.id or not item.function.name:
            raise ValueError("expected a direct local tool request")
        try:
            args = _arguments(item.function.arguments)
        except ValueError:
            if truncated:
                continue
            raise
        calls.append(
            RequestedTool.model_validate(
                {"call_id": item.id, "name": item.function.name, "args": args}
            )
        )
    stop_reason = _STOP.get(choice.finish_reason)
    if stop_reason is None:
        raise ValueError("unexpected local finish reason")
    if choice.finish_reason == "stop" and calls:
        stop_reason = "tool_use"
    if refused:
        stop_reason = "refusal"
        calls = []
        if message.refusal:
            text = text if text else message.refusal
    content = ModelContent(
        text=text,
        reasoning=reasoning,
        tool_calls=tuple(calls),
        stop_reason=stop_reason,
    )
    if stop_reason == "tool_use" and not calls:
        raise ValueError("tool_use stop without a tool request")
    if truncated:
        content = content.model_copy(update={"tool_calls": ()})
    return Reply(content, _usage(response))
