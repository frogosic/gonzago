"""Offline conversion between worker turns and Mistral chat completions."""

import json
from dataclasses import dataclass
from typing import cast

from mistralai.client.errors import MistralError
from mistralai.client.models import (
    ChatCompletionRequestMessageTypedDict,
    ChatCompletionResponse,
    PromptTokensDetails,
    TextChunk,
    ThinkChunk,
    ToolCall,
    ToolTypedDict,
    UsageInfo,
)
from mistralai.client.types.basemodel import Unset
from pydantic import ValidationError

from gonzago.agents.gateway import Reply
from gonzago.agents.pricing import TokenUsage
from gonzago.agents.worker import WorkerContext
from gonzago.events.schema import ModelContent, RequestedTool
from gonzago.sandbox.tools import Result, encode_result

_STOP = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "length": "max_tokens",
    "model_length": "model_context_window_exceeded",
}
_USAGE_COUNTS = ("prompt_tokens", "completion_tokens", "total_tokens")
# https://docs.mistral.ai/resources/error-glossary
_TOO_LONG_CODE = "3059"
_TOO_LONG_TYPE = "invalid_request_prompt_too_long"


@dataclass(frozen=True)
class WorkerMessages:
    messages: list[ChatCompletionRequestMessageTypedDict]
    tools: list[ToolTypedDict]


def _tool(spec: Result) -> ToolTypedDict:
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
    messages: list[ChatCompletionRequestMessageTypedDict] = [
        {"role": "user", "content": context.prompt}
    ]
    for exchange in context.history:
        ids = [request.call_id for request in exchange.requests]
        if not ids or len(set(ids)) != len(ids) or ids != [r.call_id for r in exchange.results]:
            raise ValueError("expected one ordered result per tool request")
        assistant: ChatCompletionRequestMessageTypedDict = {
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
        names = {request.call_id: request.name for request in exchange.requests}
        for reply in exchange.results:
            output = encode_result(reply.result).decode()
            if reply.budget_note is not None:
                output = f"{output}\n{reply.budget_note}"
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": reply.call_id,
                    "name": names[reply.call_id],
                    "content": output,
                }
            )
    return WorkerMessages(messages, [_tool(spec) for spec in context.tools])


def _missing(value: object) -> bool:
    return value is None or isinstance(value, Unset)


def _require_usage_counts(response: ChatCompletionResponse) -> None:
    usage = cast(object, response.usage)
    if usage is None:
        raise ValueError("missing token usage")
    if not isinstance(usage, UsageInfo):
        raise ValueError("invalid Mistral response") from None
    dumped = usage.model_dump(warnings=False, exclude_unset=True)
    for key in _USAGE_COUNTS:
        if type(dumped.get(key)) is not int:
            raise ValueError("missing token usage")


def _usage(response: ChatCompletionResponse) -> TokenUsage:
    usage = response.usage
    prompt, completion, total = usage.prompt_tokens, usage.completion_tokens, usage.total_tokens
    if type(prompt) is not int or type(completion) is not int or type(total) is not int:
        raise ValueError("missing token usage")
    if total != prompt + completion:
        raise ValueError("inconsistent token usage")
    extras = cast(dict[str, object], usage.additional_properties or {})
    if set(extras) - {"completion_tokens_details"}:
        raise ValueError("unexpected usage fields")
    details_out = extras.get("completion_tokens_details")
    if details_out is not None:
        if not isinstance(details_out, dict):
            raise ValueError("invalid Mistral response") from None
        reasoning_details = cast(dict[str, object], details_out)
        if set(reasoning_details) - {"reasoning_tokens"}:
            raise ValueError("unexpected usage fields")
        reasoning = reasoning_details.get("reasoning_tokens", 0)
        if type(reasoning) is not int or reasoning < 0 or reasoning > completion:
            raise ValueError("inconsistent reasoning usage")
    audio_seconds = usage.prompt_audio_seconds
    if not _missing(audio_seconds) and audio_seconds != 0:
        raise ValueError("unexpected audio usage")
    details = usage.prompt_tokens_details
    cached = 0
    if isinstance(details, PromptTokensDetails):
        audio_tokens = details.audio_tokens
        if type(audio_tokens) is int and audio_tokens:
            raise ValueError("unexpected audio usage")
        cached_tokens = details.cached_tokens
        if type(cached_tokens) is not int:
            raise ValueError("missing token usage")
        cached = cached_tokens
    elif not _missing(details):
        raise ValueError("invalid Mistral response") from None
    if cached > prompt:
        raise ValueError("cached tokens exceed input tokens")
    if not _missing(usage.service_tier) and usage.service_tier != "standard":
        raise ValueError("unsupported billing tier")
    return TokenUsage(
        uncached_input=prompt - cached,
        output=completion,
        cache_read=cached,
    )


def rejected_as_too_long(error: Exception) -> bool:
    """Whether Mistral refused a request with its documented code for a prompt too long."""
    if not isinstance(error, MistralError) or error.status_code != 400:
        return False
    try:
        body: object = json.loads(error.body)
    except ValueError:
        return False
    if not isinstance(body, dict):
        return False
    detail = cast(dict[object, object], body)
    return detail.get("code") == _TOO_LONG_CODE or detail.get("type") == _TOO_LONG_TYPE


def parse_reply(response: ChatCompletionResponse, *, expected_model: str) -> Reply:
    """Translate a complete SDK response without executing requested tools."""
    try:
        return _parse_reply(response, expected_model=expected_model)
    except ValidationError:
        raise ValueError("invalid Mistral response") from None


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


def _reasoning(chunk: ThinkChunk) -> str:
    parts: list[str] = []
    for item in chunk.thinking:
        if isinstance(item, TextChunk):
            parts.append(item.text)
        else:
            raise ValueError("unsupported Mistral content block")
    return "".join(parts)


def _content(raw: object) -> tuple[list[str], list[str]]:
    text: list[str] = []
    reasoning: list[str] = []
    if _missing(raw):
        return text, reasoning
    if isinstance(raw, str):
        text.append(raw)
        return text, reasoning
    if not isinstance(raw, list):
        raise ValueError("unsupported Mistral content block")
    for chunk in cast(list[object], raw):
        if isinstance(chunk, TextChunk):
            text.append(chunk.text)
        elif isinstance(chunk, ThinkChunk):
            reasoning.append(_reasoning(chunk))
        else:
            raise ValueError("unsupported Mistral content block")
    return text, reasoning


def _parse_reply(response: ChatCompletionResponse, *, expected_model: str) -> Reply:
    # The SDK normally constructs response objects without full schema validation.
    _require_usage_counts(response)
    # Counts are checked on the original object so SDK defaults cannot hide a gap.
    response = ChatCompletionResponse.model_validate(
        response.model_dump(warnings=False), strict=True
    )
    if response.model != expected_model:
        raise ValueError("response model differs from the priced model")
    if response.object != "chat.completion":
        raise ValueError("unexpected Mistral response object")
    if len(response.choices) != 1:
        raise ValueError("expected one Mistral completion choice")
    choice = response.choices[0]
    if choice.index != 0:
        raise ValueError("expected one Mistral completion choice")
    if choice.messages is not None:
        raise ValueError("unexpected streamed Mistral completion")
    if not _missing(choice.logprobs) or not _missing(choice.prompt_logprobs):
        raise ValueError("unexpected Mistral log probabilities")
    message = choice.message
    if message is None:
        raise ValueError("missing Mistral assistant message")
    if message.role not in (None, "assistant"):
        raise ValueError("expected a Mistral assistant message")
    if message.prefix:
        raise ValueError("unexpected Mistral prefix message")
    text, reasoning = _content(message.content)
    calls: list[RequestedTool] = []
    truncated = choice.finish_reason in ("length", "model_length")
    raw_calls = cast(object, message.tool_calls)
    calls_in: list[ToolCall] = []
    if _missing(raw_calls):
        pass
    elif isinstance(raw_calls, list):
        for raw_call in cast(list[object], raw_calls):
            if not isinstance(raw_call, ToolCall):
                raise ValueError("expected a direct local tool request")
            calls_in.append(raw_call)
    else:
        raise ValueError("expected a direct local tool request")
    for item in calls_in:
        if item.type not in (None, "function"):
            raise ValueError("expected a direct local tool request")
        if not item.id:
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
        raise ValueError("unexpected Mistral finish reason")
    content = ModelContent(
        text="".join(text),
        reasoning="\n".join(part for part in reasoning if part) or None,
        tool_calls=tuple(calls),
        stop_reason=stop_reason,
    )
    if stop_reason == "tool_use" and not calls:
        raise ValueError("tool_use stop without a tool request")
    return Reply(content, _usage(response))
