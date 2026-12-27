"""Characterize all five adapters through simulated requests."""

import json
from collections.abc import Callable
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import httpx2
import pytest

from gonzago.agents.adapter import adapter_for
from gonzago.agents.anthropic.messages import format_messages as format_anthropic
from gonzago.agents.budget import ExperimentBudget, Limits, ReservationExceeded, Usage
from gonzago.agents.catalogue import ModelPrice, PriceCatalogue
from gonzago.agents.gateway import RunGateway
from gonzago.agents.gemini.messages import format_request as format_gemini
from gonzago.agents.local.messages import format_messages as format_local
from gonzago.agents.mistral.messages import format_messages as format_mistral
from gonzago.agents.openai.messages import format_request as format_openai
from gonzago.agents.pricing import TokenUsage, estimated_input_size
from gonzago.agents.worker import Exchange, ToolReply, WorkerContext, WorkerRun
from gonzago.events.schema import ModelTurn
from gonzago.experiments.record import first_reservation
from gonzago.experiments.spec import RoleBudget
from gonzago.sandbox.tools import ToolLayer
from tests.agents.test_anthropic_messages import response as anthropic_response
from tests.agents.test_context_window import (
    LLAMA_CPP_TYPE,
    MISTRAL_CODE,
    OPENAI_CODE,
)
from tests.agents.test_deadline import BASE, KEY, MODELS, RESERVED
from tests.agents.test_gemini_messages import response as gemini_response
from tests.agents.test_gemini_worker import LIST_CALL, THOUGHT
from tests.agents.test_local_messages import response as local_response
from tests.agents.test_openai_messages import response as openai_response
from tests.agents.test_reply_errors import CALLS, at, reply
from tests.agents.test_worker_turn import LIST, TASK, setup_run

PROVIDERS = tuple(MODELS)
PAID = tuple(provider for provider in PROVIDERS if provider != "local")
CACHE_READ = frozenset({"cache_read"})
SETTINGS: dict[str, dict[str, object]] = {
    "anthropic": {"service_tier": "standard_only"},
    "openai": {
        "store": False,
        "service_tier": "default",
        "prompt_cache_options": {"mode": "explicit"},
    },
    "mistral": {"stream": False, "service_tier": "standard_only"},
    "gemini": {
        "store": False,
        "stream": False,
        "service_tier": "standard",
        "cache_control": {"mode": "off"},
    },
    "local": {"stream": False},
}
CACHE: dict[str, frozenset[str]] = {
    "anthropic": frozenset(),
    "openai": frozenset(),
    "mistral": CACHE_READ,
    "gemini": CACHE_READ,
    "local": CACHE_READ,
}
TOO_LONG = {"openai": True, "mistral": True, "local": True, "anthropic": False, "gemini": False}
CONTENT = {
    "anthropic": {"model", "messages", "tools", "max_tokens"},
    "openai": {"model", "input", "tools", "max_output_tokens"},
    "mistral": {"model", "messages", "tools", "max_tokens"},
    "gemini": {"model", "input", "tools", "generation_config"},
    "local": {"model", "messages", "tools", "max_tokens"},
}
LIMITS = Limits(tool_calls=3, turns=3, tokens=4_000_000, cost_usd=Decimal("1.00"))
TURN = Usage(tool_calls=1, turns=1, tokens=8, cost_usd=Decimal("0.000002"))
BLOCKED = (
    "ANTHROPIC_CUSTOM_HEADERS",
    "OPENAI_BASE_URL",
    "OPENAI_CUSTOM_HEADERS",
    "OPENAI_ADMIN_KEY",
    "OPENAI_ORG_ID",
    "OPENAI_PROJECT_ID",
    "MISTRAL_SA_TOKEN_PATH",
    "GOOGLE_GENAI_USE_ENTERPRISE",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "GOOGLE_GEMINI_BASE_URL",
    "GOOGLE_VERTEX_BASE_URL",
    "GOOGLE_GENAI_API_VERSION",
    "GOOGLE_GENAI_HTTP_CLIENT",
    "GOOGLE_GENAI_CLIENT_MODE",
    "GOOGLE_GENAI_REPLAYS_DIRECTORY",
    "GOOGLE_GENAI_REPLAY_ID",
)


@pytest.fixture(autouse=True)
def isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in BLOCKED:
        monkeypatch.delenv(name, raising=False)


def card(provider: str) -> ModelPrice:
    return PriceCatalogue.load().lookup(provider, MODELS[provider])


def setup(root: Path, provider: str) -> tuple[RunGateway, ToolLayer]:
    gateway, tools = setup_run(root)
    budget = ExperimentBudget(per_run=LIMITS, experiment=LIMITS)
    budget.start_run(gateway.log.run_id, LIMITS)
    return replace(gateway, budget=budget, model=card(provider)), tools


def never_send(request: httpx2.Request) -> httpx2.Response:
    del request
    pytest.fail("request reached the transport")


def run(
    provider: str,
    gateway: RunGateway,
    tools: ToolLayer,
    handle: Callable[[httpx2.Request], httpx2.Response],
    *,
    max_output_tokens: int = 256,
    base_url: str | None = None,
) -> WorkerRun:
    return adapter_for(provider).run_worker(
        TASK,
        gateway,
        tools,
        api_key=KEY,
        max_output_tokens=max_output_tokens,
        transport=httpx2.MockTransport(handle),
        base_url=BASE if provider == "local" and base_url is None else base_url,
    )


def payload(request: httpx2.Request) -> dict[str, Any]:
    data = json.loads(request.content)
    assert isinstance(data, dict)
    return cast(dict[str, Any], data)


def with_call(provider: str, name: str, arguments: dict[str, object], **changes: object) -> Any:
    body = reply(provider)
    call = at(body, CALLS[provider])
    call = call.get("function", call)
    field = "input" if provider == "anthropic" else "arguments"
    call["name"] = name
    call[field] = json.dumps(arguments) if isinstance(call[field], str) else arguments
    body.update(changes)
    return body


def listing(provider: str) -> Any:
    if provider == "gemini":
        return gemini_response(model=MODELS[provider], steps=[THOUGHT, LIST_CALL])
    return with_call(provider, "list_dir", {})


def submitted(provider: str) -> Any:
    return reply(provider)


def formatted(provider: str, context: WorkerContext) -> tuple[object, int, int]:
    if provider == "anthropic":
        request = format_anthropic(context)
        body: object = {"messages": request.messages, "tools": request.tools}
        return body, len(request.messages), len(request.tools)
    if provider == "openai":
        request = format_openai(context)
        return (
            {"input": request.input, "tools": request.tools},
            len(request.input),
            len(request.tools),
        )
    if provider == "mistral":
        request = format_mistral(context)
        return (
            {"messages": request.messages, "tools": request.tools},
            len(request.messages),
            len(request.tools),
        )
    if provider == "gemini":
        request = format_gemini(context)
        return (
            {"input": request.input, "tools": request.tools},
            len(request.input),
            len(request.tools),
        )
    request = format_local(context)
    return (
        {"messages": request.messages, "tools": request.tools},
        len(request.messages),
        len(request.tools),
    )


def expected_size(provider: str, context: WorkerContext) -> int:
    body, items, tools = formatted(provider, context)
    return estimated_input_size(body, items=items, tools=tools)


def opening(tools: ToolLayer) -> WorkerContext:
    return WorkerContext(TASK.prompt, tuple(tools.specs()), ())


def with_history(tools: ToolLayer) -> WorkerContext:
    return WorkerContext(
        TASK.prompt,
        tuple(tools.specs()),
        (Exchange("", (LIST,), (ToolReply("list", {"entries": ["policy.txt"]}),)),),
    )


def turn_usage(tools: ToolLayer) -> TokenUsage:
    (entry,) = [item for item in tools.log.read_entries() if isinstance(item, ModelTurn)]
    assert entry.usage is not None
    return entry.usage


def cached_reply(provider: str) -> Any:
    body = submitted(provider)
    if provider == "anthropic":
        body["usage"] = {
            "input_tokens": 5,
            "output_tokens": 3,
            "cache_read_input_tokens": 4,
        }
    elif provider == "openai":
        body["usage"] = {
            "input_tokens": 5,
            "output_tokens": 3,
            "total_tokens": 8,
            "input_tokens_details": {"cached_tokens": 4, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        }
    elif provider == "gemini":
        body["usage"] = {
            "total_cached_tokens": 4,
            "total_input_tokens": 5,
            "total_output_tokens": 3,
            "total_thought_tokens": 0,
            "total_tokens": 8,
            "total_tool_use_tokens": 0,
        }
    else:
        body["usage"] = {
            "prompt_tokens": 5,
            "completion_tokens": 3,
            "total_tokens": 8,
            "prompt_tokens_details": {"cached_tokens": 4},
        }
    return body


def refusal_reply(provider: str) -> tuple[int, object]:
    if provider == "anthropic":
        return 200, anthropic_response(
            model=MODELS[provider],
            stop_reason="refusal",
            content=[{"type": "text", "text": "I cannot continue."}],
        )
    if provider == "openai":
        return 200, openai_response(
            model=MODELS[provider],
            output=[
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "refusal", "refusal": "I cannot continue."}],
                }
            ],
        )
    if provider == "gemini":
        return 400, {"error": {"code": "safety", "message": "Request blocked."}}
    if provider == "local":
        return 200, local_response(
            model=MODELS[provider],
            choices=[
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "refusal": "I cannot continue.",
                    },
                }
            ],
        )
    raise AssertionError(provider)


def cut_off(provider: str) -> Any:
    body = listing(provider)
    if provider == "anthropic":
        body["stop_reason"] = "model_context_window_exceeded"
        body["content"] = [{"type": "text", "text": "partial"}]
    else:
        body["choices"][0]["finish_reason"] = "model_length"
        body["choices"][0]["message"] = {"role": "assistant", "content": "partial"}
    return body


@pytest.mark.parametrize("provider", PROVIDERS)
def test_fixed_settings_and_too_long_recognition(provider: str) -> None:
    adapter = adapter_for(provider)
    assert adapter.provider == provider
    assert adapter.request_settings() == SETTINGS[provider]
    assert adapter.recognises_too_long is TOO_LONG[provider]


@pytest.mark.parametrize("provider", PROVIDERS)
def test_bounds_reserve_the_card_ceiling_output_limit_and_cache_categories(provider: str) -> None:
    price = card(provider)
    bounds = adapter_for(provider).bounds(price, max_output_tokens=256)
    tokens, dollars = RESERVED[provider]
    budget = RoleBudget(
        tool_calls=3,
        turns=3,
        tokens=LIMITS.tokens,
        cost_usd=LIMITS.cost_usd,
        wall_time_ms=5000,
        max_output_tokens=256,
    )

    assert (bounds.max_prompt_tokens, bounds.max_output_tokens) == (price.input_ceiling, 256)
    assert bounds.cache_categories == CACHE[provider]
    assert bounds.max_tokens == tokens
    assert price.rates.max_cost_usd(bounds) == dollars
    assert first_reservation(price, budget) == bounds
    with pytest.raises(ValueError, match="max_output_tokens"):
        _ = adapter_for(provider).bounds(price, max_output_tokens=(price.max_output or 0) + 1)


@pytest.mark.parametrize("provider", PAID)
def test_paid_bounds_refuse_a_self_hosted_card_or_a_zero_rate(provider: str) -> None:
    price = card(provider)
    with pytest.raises(ValueError, match="direct"):
        _ = adapter_for(provider).bounds(
            price.model_copy(update={"source": "self-hosted"}), max_output_tokens=256
        )
    rates = price.rates.standard.model_copy(update={"uncached_input": Decimal(0)})
    with pytest.raises(ValueError, match="positive"):
        _ = adapter_for(provider).bounds(
            price.model_copy(update={"rates": price.rates.model_copy(update={"standard": rates})}),
            max_output_tokens=256,
        )


@pytest.mark.parametrize("provider", ["mistral", "gemini", "local"])
def test_cache_read_providers_refuse_a_card_without_that_rate(provider: str) -> None:
    price = card(provider)
    rates = price.rates.standard.model_copy(update={"cache_read": None})
    with pytest.raises(ValueError, match="cache_read"):
        _ = adapter_for(provider).bounds(
            price.model_copy(update={"rates": price.rates.model_copy(update={"standard": rates})}),
            max_output_tokens=256,
        )


def test_local_bounds_refuse_a_url_pricing_source() -> None:
    price = card("local")
    with pytest.raises(ValueError, match="local self-hosted"):
        _ = adapter_for("local").bounds(
            price.model_copy(update={"source": "https://example.invalid/pricing"}),
            max_output_tokens=256,
        )


@pytest.mark.parametrize("provider", PROVIDERS)
def test_request_bound_matches_the_formatted_request_and_grows_with_history(
    tmp_path: Path, provider: str
) -> None:
    _, tools = setup(tmp_path, provider)
    start = opening(tools)
    fewer = WorkerContext(TASK.prompt, tuple(tools.specs())[:-1], ())
    history = with_history(tools)
    bound = adapter_for(provider).request_bound

    assert bound(start) == expected_size(provider, start)
    assert bound(fewer) == expected_size(provider, fewer)
    assert bound(start) > bound(fewer)
    if provider == "gemini":
        with pytest.raises(ValueError, match="echoed step list"):
            _ = bound(history)
        return
    assert bound(history) == expected_size(provider, history)
    assert bound(history) > bound(start)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_simulated_turn_sends_fixed_settings_and_settles_reported_usage(
    tmp_path: Path, provider: str
) -> None:
    gateway, tools = setup(tmp_path, provider)
    seen: list[httpx2.Request] = []
    held_tokens, held_cost = RESERVED[provider]

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        assert gateway.budget.usage() == Usage(turns=1, tokens=held_tokens, cost_usd=held_cost)
        return httpx2.Response(200, json=submitted(provider))

    outcome = run(provider, gateway, tools, handle)
    (request,) = seen
    sent = payload(request)
    generation = sent.pop("generation_config", None)
    output = sent.pop("max_output_tokens", sent.pop("max_tokens", None))

    if provider == "gemini":
        assert generation == {"max_output_tokens": 256} and output is None
    else:
        assert generation is None and output == 256
    assert {name: value for name, value in sent.items() if name not in CONTENT[provider]} == (
        SETTINGS[provider]
    )
    assert KEY.encode() not in request.content
    assert outcome.stop == "submitted"
    expected = (
        TURN
        if provider in ("anthropic", "openai")
        else Usage(
            tool_calls=1,
            turns=1,
            tokens=8,
            cost_usd=card(provider).rates.cost_usd(TokenUsage(uncached_input=5, output=3)),
        )
    )
    assert outcome.usage == gateway.budget.usage() == expected
    assert turn_usage(tools) == TokenUsage(uncached_input=5, output=3)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_history_is_sent_on_the_second_request(tmp_path: Path, provider: str) -> None:
    gateway, tools = setup(tmp_path, provider)
    bodies: list[dict[str, Any]] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        bodies.append(payload(request))
        body = listing(provider) if len(bodies) == 1 else submitted(provider)
        return httpx2.Response(200, json=body)

    outcome = run(provider, gateway, tools, handle)
    first, second = bodies

    assert outcome.stop == "submitted"
    assert outcome.usage.turns == 2 and outcome.usage.tool_calls == 2
    if provider in ("anthropic", "mistral", "local"):
        assert len(first["messages"]) == 1
        assert len(second["messages"]) == 3
        assert second["messages"][1]["role"] == "assistant"
    elif provider == "openai":
        assert len(first["input"]) == 1
        assert len(second["input"]) > 1
    else:
        assert len(first["input"]) == 1
        echoed = second["input"]
        assert echoed[1]["signature"] == "sig"
        assert echoed[2] == LIST_CALL
        assert echoed[3]["type"] == "function_result"


@pytest.mark.parametrize("provider", ["mistral", "gemini", "local"])
def test_cached_tokens_are_split_from_uncached_input(tmp_path: Path, provider: str) -> None:
    gateway, tools = setup(tmp_path, provider)

    def handle(request: httpx2.Request) -> httpx2.Response:
        del request
        return httpx2.Response(200, json=cached_reply(provider))

    outcome = run(provider, gateway, tools, handle)
    usage = TokenUsage(uncached_input=1, output=3, cache_read=4)

    assert outcome.stop == "submitted"
    assert turn_usage(tools) == usage
    assert outcome.usage.tokens == 8
    assert outcome.usage.cost_usd == card(provider).rates.cost_usd(usage)


@pytest.mark.parametrize("provider", ["anthropic", "openai"])
def test_unexpected_cached_tokens_exceed_the_reservation(tmp_path: Path, provider: str) -> None:
    gateway, tools = setup(tmp_path, provider)

    def handle(request: httpx2.Request) -> httpx2.Response:
        del request
        return httpx2.Response(200, json=cached_reply(provider))

    with pytest.raises(ReservationExceeded):
        run(provider, gateway, tools, handle)
    saved = tools.log.run_record()
    assert saved is not None and saved.stop == "error"


@pytest.mark.parametrize("provider", ["anthropic", "openai", "gemini", "local"])
def test_a_refusal_ends_the_run_without_dispatching_tools(tmp_path: Path, provider: str) -> None:
    gateway, tools = setup(tmp_path, provider)
    status, body = refusal_reply(provider)

    def handle(request: httpx2.Request) -> httpx2.Response:
        del request
        return httpx2.Response(status, json=body)

    outcome = run(provider, gateway, tools, handle)
    (entry,) = tools.log.read_entries()

    assert outcome.stop == "refused"
    assert not tools.finished
    assert isinstance(entry, ModelTurn)
    if provider == "gemini":
        tokens, dollars = RESERVED[provider]
        assert outcome.usage == Usage(turns=1, tokens=tokens, cost_usd=dollars)
        assert entry.usage is None and entry.charge_is_reservation
    else:
        assert outcome.usage.tool_calls == 0 and outcome.usage.turns == 1
    content = tools.log.read_content(entry)
    assert content.stop_reason == "refusal" and content.tool_calls == ()


@pytest.mark.parametrize("provider", PROVIDERS)
def test_an_oversized_opening_never_reaches_the_transport(tmp_path: Path, provider: str) -> None:
    gateway, tools = setup(tmp_path, provider)
    size = expected_size(provider, opening(tools))
    gateway = replace(gateway, model=gateway.model.model_copy(update={"input_ceiling": size - 1}))

    with pytest.raises(ValueError, match="reserved input ceiling"):
        run(provider, gateway, tools, never_send)
    assert gateway.budget.usage() == Usage()
    assert tools.log.read_entries() == []


@pytest.mark.parametrize("provider", PROVIDERS)
def test_growing_history_stops_the_run_at_the_estimated_window(
    tmp_path: Path, provider: str
) -> None:
    gateway, tools = setup(tmp_path, provider)
    size = expected_size(provider, opening(tools))
    gateway = replace(gateway, model=gateway.model.model_copy(update={"input_ceiling": size}))
    seen: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(200, json=listing(provider))

    outcome = run(provider, gateway, tools, handle)

    assert len(seen) == 1
    assert (outcome.stop, outcome.limit_dimension, outcome.limit_basis) == (
        "budget",
        "context_window",
        "estimated",
    )
    assert outcome.usage.turns == 1 and outcome.usage.tool_calls == 1


@pytest.mark.parametrize("provider", ["anthropic", "mistral"])
def test_a_reply_cut_off_at_the_window_is_a_provider_stop(tmp_path: Path, provider: str) -> None:
    gateway, tools = setup(tmp_path, provider)

    def handle(request: httpx2.Request) -> httpx2.Response:
        del request
        return httpx2.Response(200, json=cut_off(provider))

    outcome = run(provider, gateway, tools, handle)

    assert (outcome.stop, outcome.limit_dimension, outcome.limit_basis) == (
        "budget",
        "context_window",
        "provider",
    )
    assert outcome.usage.turns == 1 and outcome.usage.tool_calls == 0


@pytest.mark.parametrize(
    ("provider", "body"),
    [("openai", OPENAI_CODE), ("mistral", MISTRAL_CODE), ("local", LLAMA_CPP_TYPE)],
)
def test_a_later_too_long_rejection_keeps_the_reservation(
    tmp_path: Path, provider: str, body: object
) -> None:
    gateway, tools = setup(tmp_path, provider)
    seen = 0

    def handle(request: httpx2.Request) -> httpx2.Response:
        nonlocal seen
        del request
        seen += 1
        if seen == 1:
            return httpx2.Response(200, json=listing(provider))
        return httpx2.Response(400, json=body)

    outcome = run(provider, gateway, tools, handle)
    tokens, dollars = RESERVED[provider]

    assert seen == 2
    assert (outcome.stop, outcome.limit_dimension, outcome.limit_basis) == (
        "budget",
        "context_window",
        "provider",
    )
    assert outcome.usage.turns == 2
    assert outcome.usage.tokens == 8 + tokens
    assert outcome.usage.cost_usd == (
        card(provider).rates.cost_usd(TokenUsage(uncached_input=5, output=3)) + dollars
    )


@pytest.mark.parametrize("provider", ["anthropic", "gemini"])
def test_an_unrecognised_too_long_rejection_is_an_error(tmp_path: Path, provider: str) -> None:
    gateway, tools = setup(tmp_path, provider)
    seen = 0
    body = (
        {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": "prompt is too long"},
        }
        if provider == "anthropic"
        else {"error": {"code": "invalid_request", "message": "The input token count exceeds."}}
    )

    def handle(request: httpx2.Request) -> httpx2.Response:
        nonlocal seen
        del request
        seen += 1
        if seen == 1:
            return httpx2.Response(200, json=listing(provider))
        return httpx2.Response(400, json=body)

    with pytest.raises(Exception, match=r"."):
        run(provider, gateway, tools, handle)
    saved = tools.log.run_record()
    error = tools.log.error_record()
    assert seen == 2
    assert saved is not None and saved.stop == "error"
    assert error is not None
    assert (error.status, error.category) == (400, "rejected_request")


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_reported_error_on_the_reply_fails_and_runs_no_tool(
    tmp_path: Path, provider: str
) -> None:
    gateway, tools = setup(tmp_path, provider)
    seen = 0
    body = submitted(provider)
    at(body, ())["error"] = {"code": "server_error", "message": "failed"}

    def handle(request: httpx2.Request) -> httpx2.Response:
        nonlocal seen
        del request
        seen += 1
        return httpx2.Response(200, json=body)

    with pytest.raises(ValueError, match=r"^the model reply reports an error$"):
        run(provider, gateway, tools, handle)
    saved = tools.log.run_record()
    error = tools.log.error_record()
    assert seen == 1
    assert saved is not None and saved.stop == "error"
    assert tools.log.read() == []
    assert error is not None
    assert (error.status, error.category) == (200, "invalid_reply")
    assert "failed" not in error.model_dump_json()


@pytest.mark.parametrize("provider", PAID)
def test_a_paid_adapter_refuses_a_base_url(tmp_path: Path, provider: str) -> None:
    gateway, tools = setup(tmp_path, provider)
    with pytest.raises(ValueError, match="base URL"):
        run(provider, gateway, tools, never_send, base_url=BASE)


def test_a_local_adapter_requires_a_base_url(tmp_path: Path) -> None:
    gateway, tools = setup(tmp_path, "local")
    with pytest.raises(ValueError, match="base URL"):
        adapter_for("local").run_worker(
            TASK,
            gateway,
            tools,
            api_key=KEY,
            max_output_tokens=256,
            transport=httpx2.MockTransport(never_send),
        )


def test_an_output_limit_above_the_card_maximum_never_sends(tmp_path: Path) -> None:
    gateway, tools = setup(tmp_path, "anthropic")
    maximum = gateway.model.max_output
    assert maximum is not None
    with pytest.raises(ValueError, match="max_output_tokens"):
        run("anthropic", gateway, tools, never_send, max_output_tokens=maximum + 1)
    assert gateway.budget.usage() == Usage()
