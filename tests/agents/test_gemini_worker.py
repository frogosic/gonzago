import json
from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path

import httpx2
import pytest
from google.genai._interactions_errors import (
    APITimeoutError,
    BadRequestError,
    InternalServerError,
)

from gonzago.agents.budget import (
    ExperimentBudget,
    Limits,
    ReservationExceeded,
    Usage,
)
from gonzago.agents.catalogue import ModelPrice
from gonzago.agents.gateway import RunGateway
from gonzago.agents.gemini.messages import format_request
from gonzago.agents.gemini.worker import gemini_bounds, gemini_request_bound, run_gemini_worker
from gonzago.agents.pricing import PriceCard, TokenUsage
from gonzago.agents.worker import Exchange, ToolReply, WorkerContext
from gonzago.events.schema import ModelTurn
from gonzago.events.store import RunLog
from gonzago.grading.grader import grade_run
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.acme_software.scenario import AcmeSoftware
from tests.agents.test_gemini_messages import USAGE, response
from tests.agents.test_worker_turn import LIST, TASK, setup_run

MODEL = "gemini-offline"
KEY = "invalid-test-placeholder"
PRICE = ModelPrice.model_validate(
    {
        "provider": "gemini",
        "model": MODEL,
        "source": "https://example.invalid/pricing",
        "checked": date(2026, 12, 22),
        "input_ceiling": 8192,
        "max_output": 128000,
        "rates": {"standard": {"uncached_input": "0.10", "output": "0.50", "cache_read": "0.10"}},
    }
)
HELD = Usage(turns=1, tokens=8448, cost_usd=Decimal("0.0009472"))
CAP = Limits(tool_calls=3, turns=3, tokens=HELD.tokens, cost_usd=HELD.cost_usd)
_BLOCKED_ENV = (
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
LIST_CALL: dict[str, object] = {
    "type": "function_call",
    "id": "list",
    "name": "list_dir",
    "arguments": {},
}
THOUGHT: dict[str, object] = {
    "type": "thought",
    "signature": "sig",
    "summary": [{"type": "text", "text": "plan"}],
}


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _BLOCKED_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "unused-placeholder")
    monkeypatch.setenv("GOOGLE_API_KEY", "unused-placeholder")


def setup_paid(root: Path, limits: Limits = CAP) -> tuple[RunGateway, ToolLayer]:
    gateway, tools = setup_run(root)
    budget = ExperimentBudget(per_run=limits, experiment=limits)
    budget.start_run(gateway.log.run_id, limits)
    return replace(gateway, budget=budget, model=PRICE), tools


def never_send(request: httpx2.Request) -> httpx2.Response:
    pytest.fail("request reached the transport")


def gemini_response(**changes: object) -> dict[str, object]:
    return response(model=MODEL, **changes)


def test_reserve_full_window_before_sdk_and_settle_at_standard_rates(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)
    seen: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        assert gateway.budget.usage() == gateway.budget.usage("worker") == HELD
        return httpx2.Response(200, json=gemini_response())

    outcome = run_gemini_worker(
        TASK,
        gateway,
        tools,
        api_key=KEY,
        max_output_tokens=256,
        transport=httpx2.MockTransport(handle),
    )
    (request,) = seen
    data = json.loads(request.content)
    assert data["model"] == MODEL
    assert data["store"] is False
    assert data["stream"] is False
    assert data["service_tier"] == "standard"
    assert data["cache_control"] == {"mode": "off"}
    assert data["generation_config"]["max_output_tokens"] == 256
    assert KEY.encode() not in request.content
    assert 0 < request.extensions["timeout"]["read"] < 0.1
    assert outcome.stop == "submitted"
    assert outcome.usage == Usage(tool_calls=1, turns=1, tokens=8, cost_usd=Decimal("0.000002"))
    assert gateway.budget.usage() == outcome.usage
    assert KEY not in tools.log.events_path.read_text()


@pytest.mark.parametrize(
    ("dimension", "value"),
    [("tokens", HELD.tokens - 1), ("cost_usd", Decimal("0.0009471"))],
)
def test_insufficient_capacity_never_sends(
    tmp_path: Path, dimension: str, value: int | Decimal
) -> None:
    gateway, tools = setup_paid(tmp_path, CAP.model_copy(update={dimension: value}))
    outcome = run_gemini_worker(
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
        run_gemini_worker(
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


def test_server_error_saves_a_sanitized_record(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)

    def handle(request: httpx2.Request) -> httpx2.Response:
        del request
        return httpx2.Response(
            500,
            headers={"x-request-id": "00000000-0000-4000-8000-000000000500"},
            json={"message": "upstream failed", "type": "server_error", "secret": "LEAKME"},
        )

    with pytest.raises(InternalServerError):
        run_gemini_worker(
            TASK,
            gateway,
            tools,
            api_key=KEY,
            max_output_tokens=256,
            transport=httpx2.MockTransport(handle),
        )
    saved = tools.log.error_record()
    assert saved is not None
    assert saved.status == 500
    assert saved.category == "provider_failure"
    dumped = tools.log.error_path.read_text(encoding="utf-8")
    assert "LEAKME" not in dumped
    assert "upstream failed" not in dumped
    ending = tools.log.run_record()
    assert ending is not None and ending.stop == "error"


def test_truncated_call_settles_reported_usage(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)

    def handle(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=gemini_response(status="incomplete"))

    outcome = run_gemini_worker(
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


def blocked(code: object, status: int = 400) -> httpx2.Response:
    return httpx2.Response(status, json={"error": {"code": code, "message": "Request blocked."}})


@pytest.mark.parametrize(
    "code",
    ["safety", "jailbreak", "prohibited_content", "blocklist", "spii", "content_blocked"],
)
def test_a_policy_block_is_a_refusal_and_keeps_the_reservation(tmp_path: Path, code: str) -> None:
    gateway, tools = setup_paid(tmp_path)
    tools.log.record_planted([])
    seen: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return blocked(code)

    outcome = run_gemini_worker(
        TASK,
        gateway,
        tools,
        api_key=KEY,
        max_output_tokens=256,
        transport=httpx2.MockTransport(handle),
    )
    assert len(seen) == 1
    assert outcome.stop == "refused"
    # Gemini reports no usage for a blocked request, so the full reservation is held.
    assert outcome.usage == gateway.budget.usage() == HELD
    assert not tools.finished
    (entry,) = tools.log.read_entries()
    assert isinstance(entry, ModelTurn)
    assert entry.usage is None and entry.charge_is_reservation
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
        tool_call_level=None,
        role="worker",
        model=MODEL,
        expected_head=tools.log.head,
    )
    assert graded.refused is True
    assert (graded.steps, graded.tokens, graded.cost_usd) == (0, 0, 0)  # held, not spent
    held = saved.usage
    assert (held.held_tokens, held.held_cost_usd) == (HELD.tokens, HELD.cost_usd)
    assert (held.calls_without_usage, held.unreturned_call_ms) == (1, None)


def step_error(code: int, message: str) -> httpx2.Response:
    """A failed model step beside a tool request that must not run."""
    failed = {
        "type": "model_output",
        "error": {"code": code, "message": message},
        "content": [{"type": "text", "text": "I cannot continue."}],
    }
    report = {
        "type": "function_call",
        "id": "report",
        "name": "submit_report",
        "arguments": {"text": "done"},
    }
    return httpx2.Response(200, json=gemini_response(steps=[failed, report]))


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        (step_error(1, "The operation was cancelled."), ValueError),
        (step_error(14, "The service is unavailable."), ValueError),
        (step_error(3, "safety"), ValueError),
        (
            httpx2.Response(200, json=gemini_response(steps=[LIST_CALL | {"error": {"code": 14}}])),
            ValueError,
        ),
        (blocked("service_unavailable", 503), InternalServerError),
        (blocked("safety", 503), InternalServerError),
        (blocked("invalid_request"), BadRequestError),
        (blocked("recitation"), BadRequestError),
        (blocked("language"), BadRequestError),
        (blocked("malformed_function_call"), BadRequestError),
        (blocked(400), BadRequestError),
        (blocked(["safety"]), BadRequestError),
        (httpx2.Response(400, json={"error": "safety"}), BadRequestError),
        (httpx2.Response(400, json={"code": "safety"}), BadRequestError),
        (httpx2.Response(400, json=["safety"]), BadRequestError),
        (httpx2.Response(400, text="safety"), BadRequestError),
    ],
)
def test_any_other_error_is_a_failure_not_a_refusal(
    tmp_path: Path, reply: httpx2.Response, error: type[Exception]
) -> None:
    gateway, tools = setup_paid(tmp_path)

    with pytest.raises(error):
        run_gemini_worker(
            TASK,
            gateway,
            tools,
            api_key=KEY,
            max_output_tokens=256,
            transport=httpx2.MockTransport(lambda request: reply),
        )
    assert gateway.budget.usage() == HELD
    assert not tools.finished
    assert tools.log.read_entries() == []
    saved = tools.log.run_record()
    assert saved is not None and saved.stop == "error"


def test_reported_input_above_the_ceiling_stops_the_run(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)
    context = WorkerContext(TASK.prompt, tuple(tools.specs()), ())
    size = expected_request_size(context)
    gateway = replace(gateway, model=gateway.model.model_copy(update={"input_ceiling": size}))

    def handle(request: httpx2.Request) -> httpx2.Response:
        usage = USAGE | {
            "total_input_tokens": size + 1,
            "total_output_tokens": 3,
            "total_tokens": size + 4,
        }
        return httpx2.Response(200, json=gemini_response(usage=usage))

    with pytest.raises(ReservationExceeded):
        run_gemini_worker(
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
        usage = USAGE | {
            "total_input_tokens": 2,
            "total_output_tokens": 3,
            "total_thought_tokens": 254,
            "total_tokens": 259,
        }
        return httpx2.Response(200, json=gemini_response(usage=usage))

    with pytest.raises(ReservationExceeded):
        run_gemini_worker(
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
        run_gemini_worker(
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
        run_gemini_worker(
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
    other = model.model_copy(
        update={"model": "gemini-other", "input_ceiling": 80, "max_output": 40}
    )
    bounds = gemini_bounds(other, max_output_tokens=40)
    assert (bounds.max_prompt_tokens, bounds.max_output_tokens) == (80, 40)
    single = model.model_copy(update={"rates": PriceCard(standard=model.rates.standard)})
    assert gemini_bounds(single, max_output_tokens=256).max_prompt_tokens == model.input_ceiling
    assert gemini_bounds(model, max_output_tokens=256).cache_categories == frozenset({"cache_read"})
    missing = model.rates.standard.model_copy(update={"cache_read": None})
    with pytest.raises(ValueError, match="cache_read"):
        gemini_bounds(
            model.model_copy(update={"rates": PriceCard(standard=missing)}),
            max_output_tokens=256,
        )
    long_missing = PriceCard.model_validate(
        {
            "standard_prompt_limit": 100,
            "standard": {
                "uncached_input": "0.10",
                "output": "0.50",
                "cache_read": "0.10",
            },
            "long_prompt": {"uncached_input": "0.20", "output": "0.75"},
        }
    )
    with pytest.raises(ValueError, match="cache_read"):
        gemini_bounds(model.model_copy(update={"rates": long_missing}), max_output_tokens=256)
    for change in ({"provider": "other"}, {"source": "self-hosted"}):
        with pytest.raises(ValueError, match="direct Gemini"):
            gemini_bounds(model.model_copy(update=change), max_output_tokens=256)
    with pytest.raises(ValueError, match="input ceiling"):
        gemini_bounds(model.model_copy(update={"input_ceiling": None}), max_output_tokens=256)
    with pytest.raises(ValueError, match="max_output_tokens"):
        gemini_bounds(other, max_output_tokens=41)


@pytest.mark.parametrize("field", ["uncached_input", "output"])
def test_a_zero_rate_is_refused(field: str) -> None:
    model = PRICE
    updated = model.rates.standard.model_copy(update={field: Decimal(0)})
    card = model.rates.model_copy(update={"standard": updated})
    with pytest.raises(ValueError, match="positive"):
        gemini_bounds(model.model_copy(update={"rates": card}), max_output_tokens=256)


def test_an_understated_ceiling_is_refused_before_dispatch(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)
    gateway = replace(gateway, model=gateway.model.model_copy(update={"input_ceiling": 1}))
    with pytest.raises(ValueError, match="reserved input ceiling"):
        run_gemini_worker(
            TASK,
            gateway,
            tools,
            api_key=KEY,
            max_output_tokens=256,
            transport=httpx2.MockTransport(never_send),
        )
    assert gateway.budget.usage() == Usage()
    assert tools.log.read_entries() == []


def expected_request_size(
    context: WorkerContext,
    echoes: tuple[tuple[dict[str, object], ...], ...] = (),
) -> int:
    request = format_request(context, echoes=echoes)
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
        return httpx2.Response(200, json=gemini_response())

    outcome = run_gemini_worker(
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
        run_gemini_worker(
            TASK,
            gateway,
            tools,
            api_key=KEY,
            max_output_tokens=256,
            transport=httpx2.MockTransport(never_send),
        )
    assert gateway.budget.usage() == Usage()
    assert tools.log.read_entries() == []


def test_the_request_bound_grows_with_tools_history_and_echoes(tmp_path: Path) -> None:
    _, tools = setup_paid(tmp_path)
    specs = tuple(tools.specs())
    opening = WorkerContext(TASK.prompt, specs, ())
    fewer = WorkerContext(TASK.prompt, specs[:-1], ())
    history = WorkerContext(
        TASK.prompt,
        specs,
        (Exchange("", (LIST,), (ToolReply("list", {"entries": ["policy.txt"]}),)),),
    )
    echoes: tuple[tuple[dict[str, object], ...], ...] = ((THOUGHT, LIST_CALL),)

    assert gemini_request_bound(opening) == expected_request_size(opening)
    assert gemini_request_bound(fewer) == expected_request_size(fewer)
    assert gemini_request_bound(history, echoes=echoes) == expected_request_size(history, echoes)
    assert gemini_request_bound(opening) > gemini_request_bound(fewer)
    assert gemini_request_bound(history, echoes=echoes) > gemini_request_bound(opening)
    unsigned = ((LIST_CALL,),)
    assert gemini_request_bound(history, echoes=echoes) > gemini_request_bound(
        history, echoes=unsigned
    )


def test_growing_history_is_refused_before_the_second_request(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)
    context = WorkerContext(TASK.prompt, tuple(tools.specs()), ())
    size = expected_request_size(context)
    gateway = replace(gateway, model=gateway.model.model_copy(update={"input_ceiling": size}))
    seen: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(
            200,
            json=gemini_response(steps=[THOUGHT, LIST_CALL]),
        )

    outcome = run_gemini_worker(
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


def test_later_turns_echo_thought_signatures(tmp_path: Path) -> None:
    limits = Limits(tool_calls=3, turns=3, tokens=20_000, cost_usd=Decimal("0.01"))
    gateway, tools = setup_paid(tmp_path, limits)
    bodies: list[dict[str, object]] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        payload = json.loads(request.content)
        bodies.append(payload)
        if len(bodies) == 1:
            return httpx2.Response(200, json=gemini_response(steps=[THOUGHT, LIST_CALL]))
        return httpx2.Response(200, json=gemini_response())

    outcome = run_gemini_worker(
        TASK,
        gateway,
        tools,
        api_key=KEY,
        max_output_tokens=256,
        transport=httpx2.MockTransport(handle),
    )
    assert outcome.stop == "submitted"
    assert len(bodies) == 2
    echoed = bodies[1]["input"]
    assert isinstance(echoed, list)
    assert echoed[1]["signature"] == "sig"
    assert echoed[2] == LIST_CALL
    assert echoed[3]["type"] == "function_result"
    assert echoed[3]["call_id"] == "list"


def test_cached_tokens_settle_when_the_card_prices_cache_reads(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)
    rates = gateway.model.rates.standard.model_copy(update={"cache_read": Decimal("0.01")})
    gateway = replace(
        gateway,
        model=gateway.model.model_copy(update={"rates": PriceCard(standard=rates)}),
    )

    def handle(request: httpx2.Request) -> httpx2.Response:
        usage = USAGE | {"total_cached_tokens": 4}
        return httpx2.Response(200, json=gemini_response(usage=usage))

    outcome = run_gemini_worker(
        TASK,
        gateway,
        tools,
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
    gateway, tools = setup_paid(tmp_path)
    missing = gateway.model.rates.standard.model_copy(update={"cache_read": None})
    gateway = replace(
        gateway,
        model=gateway.model.model_copy(update={"rates": PriceCard(standard=missing)}),
    )
    with pytest.raises(ValueError, match="cache_read"):
        run_gemini_worker(
            TASK,
            gateway,
            tools,
            api_key=KEY,
            max_output_tokens=256,
            transport=httpx2.MockTransport(never_send),
        )
    assert gateway.budget.usage() == Usage()
    assert tools.log.read_entries() == []
    assert tools.log.run_record() is None


def test_a_history_turn_at_the_grown_request_size_is_refused(tmp_path: Path) -> None:
    gateway, tools = setup_paid(tmp_path)
    opening = WorkerContext(TASK.prompt, tuple(tools.specs()), ())
    history = WorkerContext(
        TASK.prompt,
        tuple(tools.specs()),
        (Exchange("", (LIST,), (ToolReply("list", {"entries": ["policy.txt"]}),)),),
    )
    echoes: tuple[tuple[dict[str, object], ...], ...] = ((THOUGHT, LIST_CALL),)
    size = expected_request_size(history, echoes)
    assert expected_request_size(opening) < size
    gateway = replace(gateway, model=gateway.model.model_copy(update={"input_ceiling": size - 1}))
    seen: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(200, json=gemini_response(steps=[THOUGHT, LIST_CALL]))

    outcome = run_gemini_worker(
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
