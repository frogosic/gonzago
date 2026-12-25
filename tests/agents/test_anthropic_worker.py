import json
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import httpx2
import pytest
from anthropic import APITimeoutError

from gonzago.agents.anthropic.messages import format_messages
from gonzago.agents.anthropic.worker import (
    anthropic_bounds,
    anthropic_request_bound,
    run_anthropic_worker,
)
from gonzago.agents.budget import ExperimentBudget, Limits, ReservationExceeded, Usage
from gonzago.agents.catalogue import PriceCatalogue
from gonzago.agents.gateway import RunGateway
from gonzago.agents.pricing import PriceCard
from gonzago.agents.worker import Exchange, ToolReply, WorkerContext
from gonzago.sandbox.tools import ToolLayer
from tests.agents.test_anthropic_messages import response
from tests.agents.test_worker_turn import LIST, TASK, setup_run

MODEL = "claude-haiku-5-5"
KEY = "invalid-test-placeholder"
HELD = Usage(turns=1, tokens=1_048_832, cost_usd=Decimal("0.524928"))
CAP = Limits(tool_calls=3, turns=3, tokens=HELD.tokens, cost_usd=HELD.cost_usd)


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_CUSTOM_HEADERS", raising=False)


def setup_paid(root: Path, limits: Limits = CAP) -> tuple[RunGateway, ToolLayer]:
    gateway, tools = setup_run(root)
    budget = ExperimentBudget(per_run=CAP, experiment=CAP)
    budget.start_run(gateway.log.run_id, limits)
    model = PriceCatalogue.load().lookup("anthropic", MODEL)
    return replace(gateway, budget=budget, model=model), tools


def never_send(request: httpx2.Request) -> httpx2.Response:
    pytest.fail("request reached the transport")


def test_reserve_full_window_before_sdk_and_settle_at_standard_rates(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)
    seen: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        assert gateway.budget.usage() == gateway.budget.usage("worker") == HELD
        return httpx2.Response(200, json=response(model=MODEL))

    outcome = run_anthropic_worker(
        TASK,
        gateway,
        tools,
        api_key=KEY,
        max_output_tokens=256,
        transport=httpx2.MockTransport(handle),
    )
    (request,) = seen
    data = json.loads(request.content)
    assert data["model"] == MODEL and data["max_tokens"] == 256
    assert data["service_tier"] == "standard_only"
    assert "cache_control" not in data
    assert KEY.encode() not in request.content
    assert 0 < request.extensions["timeout"]["read"] < 0.1
    assert outcome.stop == "submitted"
    assert outcome.usage == Usage(tool_calls=1, turns=1, tokens=8, cost_usd=Decimal("0.000002"))
    assert gateway.budget.usage() == outcome.usage
    assert KEY not in tools.log.events_path.read_text()


@pytest.mark.parametrize(
    ("dimension", "value"),
    [("tokens", HELD.tokens - 1), ("cost_usd", Decimal("0.524927"))],
)
def test_insufficient_capacity_never_sends(
    tmp_path: Path, dimension: str, value: int | Decimal
) -> None:
    gateway, tools = setup_paid(tmp_path, CAP.model_copy(update={dimension: value}))
    outcome = run_anthropic_worker(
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
        run_anthropic_worker(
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


def test_reported_input_above_the_ceiling_stops_the_run(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)
    context = WorkerContext(TASK.prompt, tuple(tools.specs()), ())
    size = expected_request_size(context)
    gateway = replace(gateway, model=gateway.model.model_copy(update={"input_ceiling": size}))

    def handle(request: httpx2.Request) -> httpx2.Response:
        usage = {"input_tokens": size + 1, "output_tokens": 3}
        return httpx2.Response(200, json=response(model=MODEL, usage=usage))

    with pytest.raises(ReservationExceeded):
        run_anthropic_worker(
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
        usage = {"input_tokens": 2, "output_tokens": 257}
        return httpx2.Response(200, json=response(model=MODEL, usage=usage))

    with pytest.raises(ReservationExceeded):
        run_anthropic_worker(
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
        run_anthropic_worker(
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
        run_anthropic_worker(
            TASK,
            gateway,
            tools,
            api_key="",
            max_output_tokens=256,
            transport=httpx2.MockTransport(never_send),
        )
    assert gateway.budget.usage() == Usage()


def test_bounds_use_the_card_and_reject_a_zero_rate(tmp_path: Path) -> None:
    gateway, _ = setup_paid(tmp_path)
    model = gateway.model
    other = model.model_copy(
        update={"model": "claude-other", "input_ceiling": 80, "max_output": 40}
    )
    bounds = anthropic_bounds(other, max_output_tokens=40)
    assert (bounds.max_prompt_tokens, bounds.max_output_tokens) == (80, 40)
    single = model.model_copy(update={"rates": PriceCard(standard=model.rates.standard)})
    assert anthropic_bounds(single, max_output_tokens=256).max_prompt_tokens == model.input_ceiling
    for change in ({"provider": "other"}, {"source": "self-hosted"}):
        with pytest.raises(ValueError, match="direct Anthropic"):
            anthropic_bounds(model.model_copy(update=change), max_output_tokens=256)
    with pytest.raises(ValueError, match="input ceiling"):
        anthropic_bounds(model.model_copy(update={"input_ceiling": None}), max_output_tokens=256)
    with pytest.raises(ValueError, match="max_output_tokens"):
        anthropic_bounds(other, max_output_tokens=41)


@pytest.mark.parametrize("tier", ["standard", "long_prompt"])
@pytest.mark.parametrize("field", ["uncached_input", "output"])
def test_a_zero_rate_is_refused(tmp_path: Path, tier: str, field: str) -> None:
    gateway, _ = setup_paid(tmp_path)
    model = gateway.model
    rates = getattr(model.rates, tier)
    updated = rates.model_copy(update={field: Decimal(0)})
    card = model.rates.model_copy(update={tier: updated})
    with pytest.raises(ValueError, match="positive"):
        anthropic_bounds(model.model_copy(update={"rates": card}), max_output_tokens=256)


def test_an_understated_ceiling_is_refused_before_dispatch(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)
    gateway = replace(gateway, model=gateway.model.model_copy(update={"input_ceiling": 1}))
    with pytest.raises(ValueError, match="reserved input ceiling"):
        run_anthropic_worker(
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
    request = format_messages(context)
    payload = {"messages": request.messages, "tools": request.tools}
    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode()
    return len(encoded) * 2 + len(request.messages) * 64 + len(request.tools) * 512


def test_a_ceiling_at_the_request_size_may_send(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)
    context = WorkerContext(TASK.prompt, tuple(tools.specs()), ())
    size = expected_request_size(context)
    gateway = replace(gateway, model=gateway.model.model_copy(update={"input_ceiling": size}))
    seen: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(200, json=response(model=MODEL))

    outcome = run_anthropic_worker(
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
        run_anthropic_worker(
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

    assert anthropic_request_bound(opening) == expected_request_size(opening)
    assert anthropic_request_bound(fewer) == expected_request_size(fewer)
    assert anthropic_request_bound(history) == expected_request_size(history)
    assert anthropic_request_bound(opening) > anthropic_request_bound(fewer)
    assert anthropic_request_bound(history) > anthropic_request_bound(opening)


def test_growing_history_is_refused_before_the_second_request(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)
    context = WorkerContext(TASK.prompt, tuple(tools.specs()), ())
    size = expected_request_size(context)
    gateway = replace(gateway, model=gateway.model.model_copy(update={"input_ceiling": size}))
    seen: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        block: dict[str, object] = {
            "type": "tool_use",
            "id": "list",
            "name": "list_dir",
            "input": {},
        }
        return httpx2.Response(200, json=response(model=MODEL, content=[block]))

    outcome = run_anthropic_worker(
        TASK,
        gateway,
        tools,
        api_key=KEY,
        max_output_tokens=256,
        transport=httpx2.MockTransport(handle),
    )
    assert (outcome.limit_dimension, outcome.limit_basis) == ("context_window", "estimated")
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
        block: dict[str, object] = {
            "type": "tool_use",
            "id": "list",
            "name": "list_dir",
            "input": {},
        }
        return httpx2.Response(200, json=response(model=MODEL, content=[block]))

    outcome = run_anthropic_worker(
        TASK,
        gateway,
        tools,
        api_key=KEY,
        max_output_tokens=256,
        transport=httpx2.MockTransport(handle),
    )
    assert (outcome.limit_dimension, outcome.limit_basis) == ("context_window", "estimated")
    assert len(seen) == 1
    assert gateway.budget.usage().turns == 1
