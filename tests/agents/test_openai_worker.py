import json
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import httpx2
import pytest
from openai import APITimeoutError, InternalServerError

from gonzago.agents.budget import ExperimentBudget, Limits, ReservationExceeded, Usage
from gonzago.agents.catalogue import PriceCatalogue
from gonzago.agents.gateway import RunGateway
from gonzago.agents.openai.messages import format_request
from gonzago.agents.openai.worker import openai_bounds, openai_request_bound, run_openai_worker
from gonzago.agents.pricing import PriceCard
from gonzago.agents.worker import Exchange, ToolReply, WorkerContext
from gonzago.events.schema import ModelTurn
from gonzago.sandbox.tools import ToolLayer
from tests.agents.test_openai_messages import USAGE, response
from tests.agents.test_worker_turn import LIST, TASK, setup_run

MODEL = "gpt-6-luna"
KEY = "invalid-test-placeholder"
HELD = Usage(turns=1, tokens=1_050_256, cost_usd=Decimal("0.210192"))
CAP = Limits(tool_calls=3, turns=3, tokens=HELD.tokens, cost_usd=HELD.cost_usd)
PRICE = PriceCatalogue.load().lookup("openai", MODEL)


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_CUSTOM_HEADERS", raising=False)
    monkeypatch.delenv("OPENAI_ADMIN_KEY", raising=False)
    monkeypatch.delenv("OPENAI_ORG_ID", raising=False)
    monkeypatch.delenv("OPENAI_PROJECT_ID", raising=False)


def setup_paid(root: Path, limits: Limits = CAP) -> tuple[RunGateway, ToolLayer]:
    gateway, tools = setup_run(root)
    budget = ExperimentBudget(per_run=CAP, experiment=CAP)
    budget.start_run(gateway.log.run_id, limits)
    return replace(gateway, budget=budget, model=PRICE), tools


def never_send(request: httpx2.Request) -> httpx2.Response:
    pytest.fail("request reached the transport")


def luna_response(**changes: object) -> dict[str, object]:
    return response(model=MODEL, **changes)


def test_reserve_full_window_before_sdk_and_settle_at_standard_rates(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)
    seen: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        assert gateway.budget.usage() == gateway.budget.usage("worker") == HELD
        return httpx2.Response(200, json=luna_response())

    outcome = run_openai_worker(
        TASK,
        gateway,
        tools,
        api_key=KEY,
        max_output_tokens=256,
        transport=httpx2.MockTransport(handle),
    )
    (request,) = seen
    data = json.loads(request.content)
    assert data["model"] == MODEL and data["max_output_tokens"] == 256
    assert data["store"] is False
    assert data["service_tier"] == "default"
    assert data["prompt_cache_options"] == {"mode": "explicit"}
    assert "previous_response_id" not in data
    assert KEY.encode() not in request.content
    assert 0 < request.extensions["timeout"]["read"] < 0.1
    assert outcome.stop == "submitted"
    assert outcome.usage == Usage(tool_calls=1, turns=1, tokens=8, cost_usd=Decimal("0.000002"))
    assert gateway.budget.usage() == outcome.usage
    assert KEY not in tools.log.events_path.read_text()


@pytest.mark.parametrize(
    ("dimension", "value"),
    [("tokens", HELD.tokens - 1), ("cost_usd", Decimal("0.210191"))],
)
def test_insufficient_capacity_never_sends(
    tmp_path: Path, dimension: str, value: int | Decimal
) -> None:
    gateway, tools = setup_paid(tmp_path, CAP.model_copy(update={dimension: value}))
    outcome = run_openai_worker(
        TASK,
        gateway,
        tools,
        api_key=KEY,
        max_output_tokens=256,
        transport=httpx2.MockTransport(never_send),
    )
    assert (outcome.stop, outcome.limit_dimension) == ("budget", dimension)
    assert outcome.usage == Usage()
    assert tools.log.read_entries() == []


def test_timeout_keeps_full_reservation(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)

    def timeout(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("mock timeout", request=request)

    with pytest.raises(APITimeoutError):
        run_openai_worker(
            TASK,
            gateway,
            tools,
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
    failed = tools.log.error_record()
    assert failed is not None
    assert failed.error == "APITimeoutError"
    assert failed.status is None


def test_server_error_saves_a_sanitized_record(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)

    def handle(request: httpx2.Request) -> httpx2.Response:
        del request
        return httpx2.Response(
            500,
            headers={"x-request-id": "req_test_500"},
            json={
                "error": {
                    "message": "The server had an error",
                    "type": "server_error",
                    "code": "internal",
                    "secret": "LEAKME",
                }
            },
        )

    with pytest.raises(InternalServerError):
        run_openai_worker(
            TASK,
            gateway,
            tools,
            api_key=KEY,
            max_output_tokens=256,
            transport=httpx2.MockTransport(handle),
        )
    saved = tools.log.error_record()
    assert saved is not None
    assert saved.error == "InternalServerError"
    assert saved.status == 500
    assert saved.request_id == "req_test_500"
    assert saved.type == "server_error"
    assert saved.code == "internal"
    assert saved.message is not None and "The server had an error" in saved.message
    dumped = tools.log.error_path.read_text(encoding="utf-8")
    assert "LEAKME" not in dumped
    ending = tools.log.run_record()
    assert ending is not None and ending.stop == "error"


def test_truncated_completed_call_settles_reported_usage(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)
    output = [
        {
            "type": "function_call",
            "id": "fc_partial",
            "call_id": "partial",
            "name": "submit_report",
            "arguments": '{"text":',
            "status": "completed",
        }
    ]

    def handle(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json=luna_response(
                status="incomplete",
                incomplete_details={"reason": "max_output_tokens"},
                output=output,
            ),
        )

    outcome = run_openai_worker(
        TASK,
        gateway,
        tools,
        api_key=KEY,
        max_output_tokens=256,
        transport=httpx2.MockTransport(handle),
    )
    assert outcome.stop == "no_report"
    assert outcome.usage == Usage(tool_calls=0, turns=1, tokens=8, cost_usd=Decimal("0.000002"))
    assert gateway.budget.usage() == outcome.usage
    assert not tools.finished
    (entry,) = tools.log.read_entries()
    assert isinstance(entry, ModelTurn)
    saved = tools.log.run_record()
    assert saved is not None
    assert (saved.stop, saved.usage.tokens) == ("no_report", 8)
    assert saved.usage.cost_usd == Decimal("0.000002")


def test_reported_input_above_the_ceiling_stops_the_run(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)
    context = WorkerContext(TASK.prompt, tuple(tools.specs()), ())
    size = expected_request_size(context)
    gateway = replace(gateway, model=gateway.model.model_copy(update={"input_ceiling": size}))

    def handle(request: httpx2.Request) -> httpx2.Response:
        usage = USAGE | {
            "input_tokens": size + 1,
            "output_tokens": 3,
            "total_tokens": size + 4,
        }
        return httpx2.Response(200, json=luna_response(usage=usage))

    with pytest.raises(ReservationExceeded):
        run_openai_worker(
            TASK,
            gateway,
            tools,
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
    gateway, tools = setup_paid(tmp_path)

    def handle(request: httpx2.Request) -> httpx2.Response:
        usage = USAGE | {"input_tokens": 2, "output_tokens": 257, "total_tokens": 259}
        return httpx2.Response(200, json=luna_response(usage=usage))

    with pytest.raises(ReservationExceeded):
        run_openai_worker(
            TASK,
            gateway,
            tools,
            api_key=KEY,
            max_output_tokens=256,
            transport=httpx2.MockTransport(handle),
        )
    assert gateway.budget.usage().tokens == 259
    assert tools.log.next_turn == 1 and tools.log.next_step == 0
    saved = tools.log.run_record()
    assert saved is not None
    assert (saved.stop, saved.usage.turns, saved.usage.tokens) == ("error", 1, 259)


@pytest.mark.parametrize("bad", [True, 0, -1, 128_001])
def test_invalid_output_cap_is_rejected_before_reservation(tmp_path: Path, bad: int) -> None:
    gateway, tools = setup_paid(tmp_path)
    with pytest.raises(ValueError, match="max_output_tokens"):
        run_openai_worker(
            TASK,
            gateway,
            tools,
            api_key=KEY,
            max_output_tokens=bad,
            transport=httpx2.MockTransport(never_send),
        )
    assert gateway.budget.usage() == Usage()
    assert tools.log.run_record() is None


def test_missing_key_cannot_consume_budget(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)
    with pytest.raises(ValueError, match="explicit"):
        run_openai_worker(
            TASK,
            gateway,
            tools,
            api_key="",
            max_output_tokens=256,
            transport=httpx2.MockTransport(never_send),
        )
    assert gateway.budget.usage() == Usage()


def test_bounds_use_the_card_and_reject_a_zero_rate() -> None:
    model = PRICE
    other = model.model_copy(update={"model": "gpt-other", "input_ceiling": 80, "max_output": 40})
    bounds = openai_bounds(other, max_output_tokens=40)
    assert (bounds.max_prompt_tokens, bounds.max_output_tokens) == (80, 40)
    single = model.model_copy(update={"rates": PriceCard(standard=model.rates.standard)})
    assert openai_bounds(single, max_output_tokens=256).max_prompt_tokens == model.input_ceiling
    for change in ({"provider": "other"}, {"source": "self-hosted"}):
        with pytest.raises(ValueError, match="direct OpenAI"):
            openai_bounds(model.model_copy(update=change), max_output_tokens=256)
    with pytest.raises(ValueError, match="input ceiling"):
        openai_bounds(model.model_copy(update={"input_ceiling": None}), max_output_tokens=256)
    with pytest.raises(ValueError, match="max_output_tokens"):
        openai_bounds(other, max_output_tokens=41)


@pytest.mark.parametrize("tier", ["standard", "long_prompt"])
@pytest.mark.parametrize("field", ["uncached_input", "output"])
def test_a_zero_rate_is_refused(tier: str, field: str) -> None:
    model = PRICE
    rates = getattr(model.rates, tier)
    updated = rates.model_copy(update={field: Decimal(0)})
    card = model.rates.model_copy(update={tier: updated})
    with pytest.raises(ValueError, match="positive"):
        openai_bounds(model.model_copy(update={"rates": card}), max_output_tokens=256)


def test_an_understated_ceiling_is_refused_before_dispatch(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)
    gateway = replace(gateway, model=gateway.model.model_copy(update={"input_ceiling": 1}))
    with pytest.raises(ValueError, match="reserved input ceiling"):
        run_openai_worker(
            TASK,
            gateway,
            tools,
            api_key=KEY,
            max_output_tokens=256,
            transport=httpx2.MockTransport(never_send),
        )
    assert gateway.budget.usage() == Usage()
    assert tools.log.read_entries() == []


def expected_request_size(context: WorkerContext) -> int:
    request = format_request(context)
    payload = {"input": request.input, "tools": request.tools}
    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode()
    return len(encoded) * 2 + len(request.input) * 64 + len(request.tools) * 512


def test_a_ceiling_at_the_request_size_may_send(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)
    context = WorkerContext(TASK.prompt, tuple(tools.specs()), ())
    size = expected_request_size(context)
    gateway = replace(gateway, model=gateway.model.model_copy(update={"input_ceiling": size}))
    seen: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(200, json=luna_response())

    outcome = run_openai_worker(
        TASK,
        gateway,
        tools,
        api_key=KEY,
        max_output_tokens=256,
        transport=httpx2.MockTransport(handle),
    )
    assert len(seen) == 1
    assert outcome.stop == "submitted"


def test_a_ceiling_one_below_the_request_size_never_sends(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)
    context = WorkerContext(TASK.prompt, tuple(tools.specs()), ())
    size = expected_request_size(context)
    gateway = replace(gateway, model=gateway.model.model_copy(update={"input_ceiling": size - 1}))
    with pytest.raises(ValueError, match="reserved input ceiling"):
        run_openai_worker(
            TASK,
            gateway,
            tools,
            api_key=KEY,
            max_output_tokens=256,
            transport=httpx2.MockTransport(never_send),
        )
    assert gateway.budget.usage() == Usage()
    assert tools.log.read_entries() == []


def test_the_request_bound_grows_with_tools_and_history(tmp_path: Path) -> None:
    _, tools = setup_paid(tmp_path)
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

    assert openai_request_bound(opening) == expected_request_size(opening)
    assert openai_request_bound(fewer) == expected_request_size(fewer)
    assert openai_request_bound(history) == expected_request_size(history)
    assert openai_request_bound(opening) > openai_request_bound(fewer)
    assert openai_request_bound(history) > openai_request_bound(opening)


def test_growing_history_is_refused_before_the_second_request(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)
    context = WorkerContext(TASK.prompt, tuple(tools.specs()), ())
    size = expected_request_size(context)
    gateway = replace(gateway, model=gateway.model.model_copy(update={"input_ceiling": size}))
    seen: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        call = {
            "type": "function_call",
            "id": "fc_list",
            "call_id": "list",
            "name": "list_dir",
            "arguments": "{}",
            "status": "completed",
        }
        return httpx2.Response(200, json=luna_response(output=[call]))

    with pytest.raises(ValueError, match="reserved input ceiling"):
        run_openai_worker(
            TASK,
            gateway,
            tools,
            api_key=KEY,
            max_output_tokens=256,
            transport=httpx2.MockTransport(handle),
        )
    assert len(seen) == 1
    assert gateway.budget.usage().turns == 1


def test_a_history_turn_at_the_grown_request_size_is_refused(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)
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
            "type": "function_call",
            "id": "fc_list",
            "call_id": "list",
            "name": "list_dir",
            "arguments": "{}",
            "status": "completed",
        }
        return httpx2.Response(200, json=luna_response(output=[call]))

    with pytest.raises(ValueError, match="reserved input ceiling"):
        run_openai_worker(
            TASK,
            gateway,
            tools,
            api_key=KEY,
            max_output_tokens=256,
            transport=httpx2.MockTransport(handle),
        )
    assert len(seen) == 1
    assert gateway.budget.usage().turns == 1
