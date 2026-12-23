"""Offline conversion between worker turns and Gemini Interactions."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from google.genai.interactions import (
    FunctionCallStep,
    Interaction,
    ModelOutputStep,
    TextContent,
    ThoughtStep,
)
from pydantic import BaseModel, ValidationError
from pydantic_core import PydanticSerializationError

from gonzago.agents.gateway import Reply
from gonzago.agents.pricing import TokenUsage
from gonzago.agents.worker import WorkerContext
from gonzago.events.schema import ModelContent, RequestedTool
from gonzago.sandbox.tools import Result, encode_result

_ECHO_TYPES = frozenset({"thought", "model_output", "function_call"})
_USAGE_COUNTS = ("total_input_tokens", "total_output_tokens", "total_tokens")
_OPTIONAL_COUNTS = ("total_cached_tokens", "total_thought_tokens", "total_tool_use_tokens")
_AUDIO_COUNTS = ("total_audio_seconds", "total_audio_video_seconds", "total_standby_seconds")
# The documented codes for a request or reply blocked by policy. Codes for copyright,
# language and image output are left out, since they do not say the model declined.
# https://ai.google.dev/gemini-api/docs/safety-settings
# https://ai.google.dev/gemini-api/docs/api-errors
_REFUSAL_CODES = frozenset(
    {"safety", "jailbreak", "prohibited_content", "blocklist", "spii", "content_blocked"}
)


@dataclass(frozen=True)
class WorkerRequest:
    input: list[dict[str, object]]
    tools: list[dict[str, object]]


def _tool(spec: Result) -> dict[str, object]:
    name, description, schema = spec.get("name"), spec.get("description"), spec.get("parameters")
    if (
        not isinstance(name, str)
        or not isinstance(description, str)
        or not isinstance(schema, dict)
    ):
        raise ValueError("invalid worker tool specification")
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": dict(schema),
    }


def echo_steps(interaction: Interaction) -> tuple[dict[str, object], ...]:
    """Keep model-generated steps, including thought signatures, for the next turn."""
    echoed: list[dict[str, object]] = []
    for step in interaction.steps or []:
        dumped = cast(dict[str, object], step.model_dump(mode="json", exclude_none=True))
        if dumped.get("type") not in _ECHO_TYPES:
            raise ValueError("unsupported Gemini step")
        echoed.append(dumped)
    return tuple(echoed)


def format_request(
    context: WorkerContext,
    *,
    echoes: Sequence[Sequence[Mapping[str, object]]] = (),
) -> WorkerRequest:
    """Only expose the worker prompt, local tool schemas and visible exchanges."""
    if len(echoes) != len(context.history):
        raise ValueError("expected one echoed step list per history exchange")
    items: list[dict[str, object]] = [
        {"type": "user_input", "content": [{"type": "text", "text": context.prompt}]}
    ]
    for exchange, echoed in zip(context.history, echoes, strict=True):
        ids = [request.call_id for request in exchange.requests]
        if not ids or len(set(ids)) != len(ids) or ids != [r.call_id for r in exchange.results]:
            raise ValueError("expected one ordered result per tool request")
        call_ids = [step.get("id") for step in echoed if step.get("type") == "function_call"]
        if call_ids != ids:
            raise ValueError("echoed tool requests differ from history")
        for step in echoed:
            if step.get("type") not in _ECHO_TYPES:
                raise ValueError("unsupported Gemini step")
            items.append(dict(step))
        names = {request.call_id: request.name for request in exchange.requests}
        for reply in exchange.results:
            output = encode_result(reply.result).decode()
            if reply.budget_note is not None:
                output = f"{output}\n{reply.budget_note}"
            result: dict[str, object] = {
                "type": "function_result",
                "call_id": reply.call_id,
                "name": names[reply.call_id],
                "result": [{"type": "text", "text": output}],
            }
            if "error" in reply.result:
                result["is_error"] = True
            items.append(result)
    return WorkerRequest(items, [_tool(spec) for spec in context.tools])


def _count(value: object, *, missing: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(missing)
    return value


def _optional_count(value: object) -> int:
    if value is None:
        return 0
    return _count(value, missing="missing token usage")


def _usage(interaction: Interaction) -> TokenUsage:
    usage = interaction.usage
    if usage is None:
        raise ValueError("missing token usage")
    dumped = usage.model_dump(warnings=False)
    for key in _USAGE_COUNTS:
        if type(dumped.get(key)) is not int:
            raise ValueError("missing token usage")
    prompt = _count(usage.total_input_tokens, missing="missing token usage")
    completion = _count(usage.total_output_tokens, missing="missing token usage")
    total = _count(usage.total_tokens, missing="missing token usage")
    cached = _optional_count(usage.total_cached_tokens)
    thought = _optional_count(usage.total_thought_tokens)
    tool_use = _optional_count(usage.total_tool_use_tokens)
    if cached > prompt:
        raise ValueError("cached tokens exceed input tokens")
    if tool_use > prompt:
        raise ValueError("tool-use tokens exceed input tokens")
    if total != prompt + completion + thought:
        raise ValueError("inconsistent token usage")
    for key in _OPTIONAL_COUNTS:
        value = dumped.get(key)
        if value is not None:
            _count(value, missing="missing token usage")
    for key in _AUDIO_COUNTS:
        value = dumped.get(key)
        if value not in (None, 0):
            raise ValueError("unexpected audio usage")
    grounding = usage.grounding_tool_count
    if grounding:
        raise ValueError("unexpected hosted tool usage")
    if interaction.service_tier not in (None, "standard"):
        raise ValueError("unsupported billing tier")
    return TokenUsage(
        uncached_input=prompt - cached,
        output=completion + thought,
        cache_read=cached,
    )


def refusal_reply(error: Exception) -> Reply | None:
    """The refusal behind a failed request, or None for any other failure.

    Gemini reports a policy block as HTTP 400 with a code, and without usage.
    """
    body: object = getattr(error, "body", None)
    if getattr(error, "status_code", None) != 400 or not isinstance(body, dict):
        return None
    detail = cast(dict[object, object], body).get("error")
    if not isinstance(detail, dict):
        return None
    code = cast(dict[object, object], detail).get("code")
    if not isinstance(code, str) or code not in _REFUSAL_CODES:
        return None
    return Reply(ModelContent(text="", reasoning=None, tool_calls=(), stop_reason="refusal"), None)


def parse_reply(interaction: Interaction, *, expected_model: str) -> Reply:
    """Translate a complete SDK response without executing requested tools."""
    try:
        return _parse_reply(interaction, expected_model=expected_model)
    except ValidationError, PydanticSerializationError:
        raise ValueError("invalid Gemini response") from None


def _arguments(raw: object) -> dict[str, object]:
    if not isinstance(raw, dict):
        raise ValueError("invalid tool arguments")
    mapping = cast(dict[object, object], raw)
    args: dict[str, object] = {}
    for key, value in mapping.items():
        if not isinstance(key, str):
            raise ValueError("invalid tool arguments")
        args[key] = value
    return args


def _check_no_error(part: BaseModel) -> None:
    """Refuse a part of the reply that reports an error, on any type.

    The SDK keeps fields it does not declare, so an error can sit on a tool request
    or a text block as well as where it is documented.
    """
    for name in ("error", "errors", "is_error"):
        if getattr(part, name, None) not in (None, False, []):
            raise ValueError("unexpected Gemini error in a reply")


def _text_blocks(blocks: object) -> list[str]:
    if blocks is None:
        return []
    if not isinstance(blocks, list):
        raise ValueError("unsupported Gemini content block")
    text: list[str] = []
    for block in cast(list[object], blocks):
        if not isinstance(block, TextContent):
            raise ValueError("unsupported Gemini content block")
        if block.annotations:
            raise ValueError("unsupported Gemini content block")
        _check_no_error(block)
        text.append(block.text)
    return text


def _parse_reply(interaction: Interaction, *, expected_model: str) -> Reply:
    # The SDK accepts model IDs outside its literal list, so revalidate without strict mode.
    interaction = Interaction.model_validate(interaction.model_dump(warnings=False))
    if interaction.model != expected_model:
        raise ValueError("response model differs from the priced model")
    _check_no_error(interaction)
    if interaction.output_audio is not None or interaction.output_image is not None:
        raise ValueError("unsupported Gemini output")
    if interaction.output_video is not None:
        raise ValueError("unsupported Gemini output")
    text: list[str] = []
    reasoning: list[str] = []
    calls: list[RequestedTool] = []
    truncated = interaction.status == "incomplete"
    for step in interaction.steps or []:
        _check_no_error(step)
        if isinstance(step, ThoughtStep):
            reasoning.extend(_text_blocks(step.summary))
        elif isinstance(step, ModelOutputStep):
            text.extend(_text_blocks(step.content))
        elif isinstance(step, FunctionCallStep):
            if not step.id or not step.name:
                raise ValueError("expected a direct local tool request")
            try:
                args = _arguments(step.arguments)
            except ValueError:
                if truncated:
                    continue
                raise
            calls.append(
                RequestedTool.model_validate({"call_id": step.id, "name": step.name, "args": args})
            )
        else:
            raise ValueError("unsupported Gemini step")
    if interaction.status == "requires_action":
        if not calls:
            raise ValueError("requires_action stop without a tool request")
        stop_reason = "tool_use"
    elif interaction.status == "completed":
        stop_reason = "tool_use" if calls else "end_turn"
    elif interaction.status == "incomplete":
        stop_reason = "max_tokens"
        calls = []
    else:
        raise ValueError("unexpected Gemini interaction status")
    content = ModelContent(
        text="".join(text),
        reasoning="\n".join(part for part in reasoning if part) or None,
        tool_calls=tuple(calls),
        stop_reason=stop_reason,
    )
    if stop_reason == "tool_use" and not calls:
        raise ValueError("tool_use stop without a tool request")
    return Reply(content, _usage(interaction))
