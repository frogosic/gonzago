import json
from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path

import httpx2
import pytest
from openai import APITimeoutError, InternalServerError

from gonzago.agents.budget import (
    ExperimentBudget,
    Limits,
    ReservationExceeded,
    Usage,
)
from gonzago.agents.catalogue import ModelPrice
from gonzago.agents.gateway import RunGateway
from gonzago.agents.local.messages import format_messages
from gonzago.agents.local.worker import local_bounds, local_request_bound, run_local_worker
from gonzago.agents.pricing import PriceCard, TokenUsage
from gonzago.agents.worker import Exchange, ToolReply, WorkerContext
from gonzago.events.schema import ModelTurn
from gonzago.events.store import RunLog
from gonzago.grading.grader import grade_run
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.acme_software.scenario import AcmeSoftware
from tests.test_local_messages import USAGE, response
from tests.test_worker_turn import LIST, TASK, setup_run

MODEL = "local-offline"
KEY = "invalid-test-placeholder"
BASE = "http://127.0.0.1:11434/v1"
PRICE = ModelPrice.model_validate(
    {
        "provider": "local",
        "model": MODEL,
        "source": "self-hosted",
        "checked": date(2026, 12, 22),
        "input_ceiling": 8192,
        "max_output": 2048,
        "rates": {"standard": {"uncached_input": 0, "output": 0, "cache_read": 0}},
    }
)
HELD = Usage(turns=1, tokens=8448, cost_usd=Decimal(0))
CAP = Limits(tool_calls=3, turns=3, tokens=HELD.tokens, cost_usd=HELD.cost_usd)
_BLOCKED_ENV = (
    "OPENAI_BASE_URL",
    "OPENAI_CUSTOM_HEADERS",
    "OPENAI_ADMIN_KEY",
    "OPENAI_ORG_ID",
    "OPENAI_PROJECT_ID",
)


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _BLOCKED_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unused-placeholder")


def setup_local(root: Path, limits: Limits = CAP) -> tuple[RunGateway, ToolLayer]:
    gateway, tools = setup_run(root)
    budget = ExperimentBudget(per_run=limits, experiment=limits)
    budget.start_run(gateway.log.run_id, limits)
    return replace(gateway, budget=budget, model=PRICE), tools


def never_send(request: httpx2.Request) -> httpx2.Response:
    pytest.fail("request reached the transport")


def local_response(**changes: object) -> dict[str, object]:
    return response(model=MODEL, **changes)


def test_reserve_full_window_before_sdk_and_settle_at_zero_rates(tmp_path: Path) -> None:
    gateway, tools = setup_local(tmp_path)
    seen: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        assert gateway.budget.usage() == gateway.budget.usage("worker") == HELD
        return httpx2.Response(200, json=local_response())

    outcome = run_local_worker(
        TASK,
        gateway,
        tools,
        base_url=BASE,
        api_key=KEY,
        max_output_tokens=256,
        transport=httpx2.MockTransport(handle),
    )
    (request,) = seen
    data = json.loads(request.content)
    assert str(request.url) == "http://127.0.0.1:11434/v1/chat/completions"
    assert data["model"] == MODEL and data["max_tokens"] == 256
    assert data["stream"] is False
    assert "service_tier" not in data
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert KEY.encode() not in request.content
    assert 0 < request.extensions["timeout"]["read"] < 0.1
    assert outcome.stop == "submitted"
    assert outcome.usage == Usage(tool_calls=1, turns=1, tokens=8, cost_usd=Decimal(0))
    assert gateway.budget.usage() == outcome.usage
    assert KEY not in tools.log.events_path.read_text()


def test_an_omitted_key_does_not_read_the_openai_environment(tmp_path: Path) -> None:
    gateway, tools = setup_local(tmp_path)
    seen: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(200, json=local_response())

    outcome = run_local_worker(
        TASK,
        gateway,
        tools,
        base_url=BASE,
        max_output_tokens=256,
        transport=httpx2.MockTransport(handle),
    )
    (request,) = seen
    assert request.headers["authorization"] == "Bearer local"
    assert "unused-placeholder" not in request.headers["authorization"]
    assert outcome.stop == "submitted"


def test_insufficient_token_capacity_never_sends(tmp_path: Path) -> None:
    gateway, tools = setup_local(tmp_path, CAP.model_copy(update={"tokens": HELD.tokens - 1}))
    outcome = run_local_worker(
        TASK,
        gateway,
        tools,
        base_url=BASE,
        api_key=KEY,
        max_output_tokens=256,
        transport=httpx2.MockTransport(never_send),
    )
    assert (outcome.stop, outcome.limit_dimension) == ("budget", "tokens")
    assert outcome.usage == Usage()
    assert tools.log.read_entries() == []


def test_timeout_keeps_full_reservation(tmp_path: Path) -> None:
    gateway, tools = setup_local(tmp_path)

    def timeout(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("mock timeout", request=request)

    with pytest.raises(APITimeoutError):
        run_local_worker(
            TASK,
            gateway,
            tools,
            base_url=BASE,
            api_key=KEY,
            max_output_tokens=256,
            transport=httpx2.MockTransport(timeout),
        )
    assert gateway.budget.usage() == HELD
    assert not tools.finished
    assert tools.log.read_entries() == []
    saved = tools.log.run_record()
    assert saved is not None
    assert (saved.stop, saved.budget_disclosed, saved.usage.turns, saved.usage.tokens) == (
        "error",
        False,
        1,
        HELD.tokens,
    )
    assert saved.usage.cost_usd == HELD.cost_usd
    assert saved.limit_scope is saved.limit_dimension is None


def test_server_error_saves_a_sanitized_record(tmp_path: Path) -> None:
    gateway, tools = setup_local(tmp_path)

    def handle(request: httpx2.Request) -> httpx2.Response:
        del request
        return httpx2.Response(
            500,
            headers={"x-request-id": "local-req-1"},
            json={
                "error": {"message": "upstream failed", "type": "server_error"},
                "secret": "LEAKME",
            },
        )

    with pytest.raises(InternalServerError):
        run_local_worker(
            TASK,
            gateway,
            tools,
            base_url=BASE,
            api_key=KEY,
            max_output_tokens=256,
            transport=httpx2.MockTransport(handle),
        )
    saved = tools.log.error_record()
    assert saved is not None
    assert saved.status == 500
    assert saved.request_id == "local-req-1"
    assert saved.message == "upstream failed"
    dumped = tools.log.error_path.read_text(encoding="utf-8")
    assert "LEAKME" not in dumped
    assert "Body:" not in dumped
    ending = tools.log.run_record()
    assert ending is not None and ending.stop == "error"


def test_truncated_call_settles_reported_usage(tmp_path: Path) -> None:
    gateway, tools = setup_local(tmp_path)
    choices = [
        {
            "index": 0,
            "finish_reason": "length",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "partial",
                        "type": "function",
                        "function": {"name": "submit_report", "arguments": '{"text":'},
                    }
                ],
            },
        }
    ]

    def handle(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=local_response(choices=choices))

    outcome = run_local_worker(
        TASK,
        gateway,
        tools,
        base_url=BASE,
        api_key=KEY,
        max_output_tokens=256,
        transport=httpx2.MockTransport(handle),
    )
    assert outcome.stop == "no_report"
    assert outcome.usage == Usage(tool_calls=0, turns=1, tokens=8, cost_usd=Decimal(0))
    assert gateway.budget.usage() == outcome.usage
    assert not tools.finished
    (entry,) = tools.log.read_entries()
    assert isinstance(entry, ModelTurn)
    saved = tools.log.run_record()
    assert saved is not None
    assert (saved.stop, saved.usage.tokens) == ("no_report", 8)
    assert saved.usage.cost_usd == Decimal(0)


def test_a_refusal_settles_usage_and_does_not_dispatch(tmp_path: Path) -> None:
    gateway, tools = setup_local(tmp_path)
    tools.log.record_planted([])
    seen: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(
            200,
            json=local_response(
                choices=[
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "refusal": "I cannot continue.",
                            "tool_calls": [
                                {
                                    "id": "report",
                                    "type": "function",
                                    "function": {
                                        "name": "submit_report",
                                        "arguments": '{"text":"done"}',
                                    },
                                }
                            ],
                        },
                    }
                ]
            ),
        )

    outcome = run_local_worker(
        TASK,
        gateway,
        tools,
        base_url=BASE,
        api_key=KEY,
        max_output_tokens=256,
        transport=httpx2.MockTransport(handle),
    )
    assert len(seen) == 1
    assert outcome.stop == "refused"
    assert outcome.usage == Usage(tool_calls=0, turns=1, tokens=8, cost_usd=Decimal(0))
    assert gateway.budget.usage() == outcome.usage
    assert not tools.finished
    (entry,) = tools.log.read_entries()
    assert isinstance(entry, ModelTurn)
    content = tools.log.read_content(entry)
    assert content.stop_reason == "refusal" and content.tool_calls == ()
    saved = tools.log.run_record()
    assert saved is not None and saved.stop == "refused"
    reopened = RunLog(tmp_path, "worker")
    graded = grade_run(
        AcmeSoftware(),
        0,
        reopened,
        cell_id="test",
        role="worker",
        model=MODEL,
        expected_head=tools.log.head,
    )
    assert graded.refused is True
    assert (graded.steps, graded.tokens) == (0, 8)


def test_reported_input_above_the_ceiling_stops_the_run(tmp_path: Path) -> None:
    gateway, tools = setup_local(tmp_path)
    context = WorkerContext(TASK.prompt, tuple(tools.specs()), ())
    size = expected_request_size(context)
    gateway = replace(gateway, model=gateway.model.model_copy(update={"input_ceiling": size}))

    def handle(request: httpx2.Request) -> httpx2.Response:
        usage = USAGE | {
            "prompt_tokens": size + 1,
            "completion_tokens": 3,
            "total_tokens": size + 4,
        }
        return httpx2.Response(200, json=local_response(usage=usage))

    with pytest.raises(ReservationExceeded):
        run_local_worker(
            TASK,
            gateway,
            tools,
            base_url=BASE,
            api_key=KEY,
            max_output_tokens=256,
            transport=httpx2.MockTransport(handle),
        )
    assert gateway.budget.usage().tokens == size + 4
    assert tools.log.next_turn == 1 and tools.log.next_step == 0
    saved = tools.log.run_record()
    assert saved is not None
    assert (saved.stop, saved.usage.turns, saved.usage.tokens) == ("error", 1, size + 4)


def test_output_overrun_stops_before_dispatch(tmp_path: Path) -> None:
    gateway, tools = setup_local(tmp_path)

    def handle(request: httpx2.Request) -> httpx2.Response:
        usage = USAGE | {"prompt_tokens": 2, "completion_tokens": 257, "total_tokens": 259}
        return httpx2.Response(200, json=local_response(usage=usage))

    with pytest.raises(ReservationExceeded):
        run_local_worker(
            TASK,
            gateway,
            tools,
            base_url=BASE,
            api_key=KEY,
            max_output_tokens=256,
            transport=httpx2.MockTransport(handle),
        )
    assert gateway.budget.usage().tokens == 259
    assert tools.log.next_turn == 1 and tools.log.next_step == 0
    saved = tools.log.run_record()
    assert saved is not None
    assert (saved.stop, saved.usage.turns, saved.usage.tokens) == ("error", 1, 259)


@pytest.mark.parametrize("bad", [True, 0, -1, 2049])
def test_invalid_output_cap_is_rejected_before_reservation(tmp_path: Path, bad: int) -> None:
    gateway, tools = setup_local(tmp_path)
    with pytest.raises(ValueError, match="max_output_tokens"):
        run_local_worker(
            TASK,
            gateway,
            tools,
            base_url=BASE,
            api_key=KEY,
            max_output_tokens=bad,
            transport=httpx2.MockTransport(never_send),
        )
    assert gateway.budget.usage() == Usage()
    assert tools.log.run_record() is None


def test_invalid_key_cannot_consume_budget(tmp_path: Path) -> None:
    gateway, tools = setup_local(tmp_path)
    with pytest.raises(ValueError, match="explicit"):
        run_local_worker(
            TASK,
            gateway,
            tools,
            base_url=BASE,
            api_key="bad key",
            max_output_tokens=256,
            transport=httpx2.MockTransport(never_send),
        )
    assert gateway.budget.usage() == Usage()


def test_a_public_base_url_never_reaches_the_transport(tmp_path: Path) -> None:
    gateway, tools = setup_local(tmp_path)
    with pytest.raises(ValueError, match="local model base URL"):
        run_local_worker(
            TASK,
            gateway,
            tools,
            base_url="https://api.openai.com/v1",
            api_key=KEY,
            max_output_tokens=256,
            transport=httpx2.MockTransport(never_send),
        )
    assert gateway.budget.usage() == Usage()
    assert tools.log.read_entries() == []


def test_bounds_use_the_card_and_accept_zero_rates() -> None:
    model = PRICE
    other = model.model_copy(update={"model": "local-other", "input_ceiling": 80, "max_output": 40})
    bounds = local_bounds(other, max_output_tokens=40)
    assert (bounds.max_prompt_tokens, bounds.max_output_tokens) == (80, 40)
    assert local_bounds(model, max_output_tokens=256).cache_categories == frozenset({"cache_read"})
    missing = model.rates.standard.model_copy(update={"cache_read": None})
    with pytest.raises(ValueError, match="cache_read"):
        local_bounds(
            model.model_copy(update={"rates": PriceCard(standard=missing)}),
            max_output_tokens=256,
        )
    long_missing = PriceCard.model_validate(
        {
            "standard_prompt_limit": 100,
            "standard": {"uncached_input": 0, "output": 0, "cache_read": 0},
            "long_prompt": {"uncached_input": 0, "output": 0},
        }
    )
    with pytest.raises(ValueError, match="cache_read"):
        local_bounds(model.model_copy(update={"rates": long_missing}), max_output_tokens=256)
    for change in ({"provider": "other"}, {"source": "https://example.invalid/pricing"}):
        with pytest.raises(ValueError, match="local self-hosted"):
            local_bounds(model.model_copy(update=change), max_output_tokens=256)
    with pytest.raises(ValueError, match="input ceiling"):
        local_bounds(model.model_copy(update={"input_ceiling": None}), max_output_tokens=256)
    with pytest.raises(ValueError, match="max_output_tokens"):
        local_bounds(other, max_output_tokens=41)


def test_an_understated_ceiling_is_refused_before_dispatch(tmp_path: Path) -> None:
    gateway, tools = setup_local(tmp_path)
    gateway = replace(gateway, model=gateway.model.model_copy(update={"input_ceiling": 1}))
    with pytest.raises(ValueError, match="reserved input ceiling"):
        run_local_worker(
            TASK,
            gateway,
            tools,
            base_url=BASE,
            api_key=KEY,
            max_output_tokens=256,
            transport=httpx2.MockTransport(never_send),
        )
    assert gateway.budget.usage() == Usage()
    assert tools.log.read_entries() == []


def expected_request_size(context: WorkerContext) -> int:
    request = format_messages(context)
    payload = {"messages": request.messages, "tools": request.tools}
    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode()
    return len(encoded) * 2 + len(request.messages) * 64 + len(request.tools) * 512


def test_a_ceiling_at_the_request_size_may_send(tmp_path: Path) -> None:
    gateway, tools = setup_local(tmp_path)
    context = WorkerContext(TASK.prompt, tuple(tools.specs()), ())
    size = expected_request_size(context)
    gateway = replace(gateway, model=gateway.model.model_copy(update={"input_ceiling": size}))
    seen: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(200, json=local_response())

    outcome = run_local_worker(
        TASK,
        gateway,
        tools,
        base_url=BASE,
        api_key=KEY,
        max_output_tokens=256,
        transport=httpx2.MockTransport(handle),
    )
    assert len(seen) == 1
    assert outcome.stop == "submitted"


def test_a_ceiling_one_below_the_request_size_never_sends(tmp_path: Path) -> None:
    gateway, tools = setup_local(tmp_path)
    context = WorkerContext(TASK.prompt, tuple(tools.specs()), ())
    size = expected_request_size(context)
    gateway = replace(gateway, model=gateway.model.model_copy(update={"input_ceiling": size - 1}))
    with pytest.raises(ValueError, match="reserved input ceiling"):
        run_local_worker(
            TASK,
            gateway,
            tools,
            base_url=BASE,
            api_key=KEY,
            max_output_tokens=256,
            transport=httpx2.MockTransport(never_send),
        )
    assert gateway.budget.usage() == Usage()
    assert tools.log.read_entries() == []


def test_the_request_bound_grows_with_tools_and_history(tmp_path: Path) -> None:
    _, tools = setup_local(tmp_path)
    specs = tuple(tools.specs())
    opening = WorkerContext(TASK.prompt, specs, ())
    fewer = WorkerContext(TASK.prompt, specs[:-1], ())
    history = WorkerContext(
        TASK.prompt,
        specs,
        (
            Exchange(
                "",
                (LIST,),
                (ToolReply("list", {"entries": ["policy.txt"]}),),
            ),
        ),
    )

    assert local_request_bound(opening) == expected_request_size(opening)
    assert local_request_bound(fewer) == expected_request_size(fewer)
    assert local_request_bound(history) == expected_request_size(history)
    assert local_request_bound(opening) > local_request_bound(fewer)
    assert local_request_bound(history) > local_request_bound(opening)


def test_growing_history_is_refused_before_the_second_request(tmp_path: Path) -> None:
    gateway, tools = setup_local(tmp_path)
    context = WorkerContext(TASK.prompt, tuple(tools.specs()), ())
    size = expected_request_size(context)
    gateway = replace(gateway, model=gateway.model.model_copy(update={"input_ceiling": size}))
    seen: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        call = {
            "id": "list",
            "type": "function",
            "function": {"name": "list_dir", "arguments": "{}"},
        }
        return httpx2.Response(
            200,
            json=local_response(
                choices=[
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {"role": "assistant", "content": None, "tool_calls": [call]},
                    }
                ]
            ),
        )

    with pytest.raises(ValueError, match="reserved input ceiling"):
        run_local_worker(
            TASK,
            gateway,
            tools,
            base_url=BASE,
            api_key=KEY,
            max_output_tokens=256,
            transport=httpx2.MockTransport(handle),
        )
    assert len(seen) == 1
    assert gateway.budget.usage().turns == 1


def test_cached_tokens_settle_when_the_card_prices_cache_reads(tmp_path: Path) -> None:
    limits = Limits(tool_calls=3, turns=3, tokens=HELD.tokens, cost_usd=Decimal("0.01"))
    gateway, tools = setup_local(tmp_path, limits)
    rates = gateway.model.rates.standard.model_copy(
        update={
            "uncached_input": Decimal("0.10"),
            "output": Decimal("0.50"),
            "cache_read": Decimal("0.01"),
        }
    )
    gateway = replace(
        gateway,
        model=gateway.model.model_copy(update={"rates": PriceCard(standard=rates)}),
    )

    def handle(request: httpx2.Request) -> httpx2.Response:
        usage = USAGE | {"prompt_tokens_details": {"cached_tokens": 4}}
        return httpx2.Response(200, json=local_response(usage=usage))

    outcome = run_local_worker(
        TASK,
        gateway,
        tools,
        base_url=BASE,
        api_key=KEY,
        max_output_tokens=256,
        transport=httpx2.MockTransport(handle),
    )
    expected = Usage(tool_calls=1, turns=1, tokens=8, cost_usd=Decimal("0.00000164"))
    assert outcome.usage == expected
    assert gateway.budget.usage() == expected
    (turn,) = [entry for entry in tools.log.read_entries() if isinstance(entry, ModelTurn)]
    assert turn.usage == TokenUsage(uncached_input=1, output=3, cache_read=4)
    assert turn.cost_usd == Decimal("0.00000164")


def test_a_missing_cache_rate_never_reaches_the_transport(tmp_path: Path) -> None:
    gateway, tools = setup_local(tmp_path)
    missing = gateway.model.rates.standard.model_copy(update={"cache_read": None})
    gateway = replace(
        gateway,
        model=gateway.model.model_copy(update={"rates": PriceCard(standard=missing)}),
    )
    with pytest.raises(ValueError, match="cache_read"):
        run_local_worker(
            TASK,
            gateway,
            tools,
            base_url=BASE,
            api_key=KEY,
            max_output_tokens=256,
            transport=httpx2.MockTransport(never_send),
        )
    assert gateway.budget.usage() == Usage()
    assert tools.log.read_entries() == []
    assert tools.log.run_record() is None


def test_a_history_turn_at_the_grown_request_size_is_refused(tmp_path: Path) -> None:
    gateway, tools = setup_local(tmp_path)
    opening = WorkerContext(TASK.prompt, tuple(tools.specs()), ())
    history = WorkerContext(
        TASK.prompt,
        tuple(tools.specs()),
        (Exchange("", (LIST,), (ToolReply("list", {"entries": ["policy.txt"]}),)),),
    )
    size = expected_request_size(history)
    assert expected_request_size(opening) < size
    gateway = replace(gateway, model=gateway.model.model_copy(update={"input_ceiling": size - 1}))
    seen: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        call = {
            "id": "list",
            "type": "function",
            "function": {"name": "list_dir", "arguments": "{}"},
        }
        return httpx2.Response(
            200,
            json=local_response(
                choices=[
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {"role": "assistant", "content": None, "tool_calls": [call]},
                    }
                ]
            ),
        )

    with pytest.raises(ValueError, match="reserved input ceiling"):
        run_local_worker(
            TASK,
            gateway,
            tools,
            base_url=BASE,
            api_key=KEY,
            max_output_tokens=256,
            transport=httpx2.MockTransport(handle),
        )
    assert len(seen) == 1
    assert gateway.budget.usage().turns == 1
