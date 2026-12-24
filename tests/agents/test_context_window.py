"""A conversation that outgrows the context window ends its own run, not the experiment."""

import json
from pathlib import Path
from typing import Any

import httpx2
import pytest

from gonzago.agents.catalogue import PriceCatalogue
from gonzago.events.schema import ModelTurn, RunRecord
from gonzago.events.store import RunLog
from gonzago.experiments.runner import run_experiment
from gonzago.grading.regrade import regrade_experiment
from gonzago.grading.view import experiment_cost
from gonzago.reports.render import write_report
from gonzago.worker_check import check_worker
from tests.agents.test_deadline import (
    BASE,
    KEY,
    MODELS,
    RESERVED,
    RUNS,
    SkippingClock,
    edit_ending,
    load,
)
from tests.agents.test_reply_errors import ARGUMENTS, at, reply

type Reply = tuple[int, object]

# Every mock reply reports 5 input and 3 output tokens.
TURN_TOKENS = 8
# A request counts two units per byte, so this text alone passes every bundled input ceiling.
HUGE = "x" * 530_000

OPENAI_CODE = {
    "error": {
        "message": "Your input exceeds the context window of this model.",
        "type": "invalid_request_error",
        "param": "input",
        "code": "context_length_exceeded",
    }
}
MISTRAL_CODE = {
    "object": "error",
    "message": "Prompt > maximum context length",
    "type": "invalid_request_prompt_too_long",
    "param": None,
    "code": "3059",
    "raw_status_code": 400,
}
LLAMA_CPP_TYPE = {
    "error": {
        "code": 400,
        "message": "request (4390 tokens) exceeds the available context size (4096 tokens)",
        "type": "exceed_context_size_error",
        "n_prompt_tokens": 4390,
        "n_ctx": 4096,
    }
}
REJECTIONS: list[tuple[str, object]] = [
    ("openai", OPENAI_CODE),
    ("mistral", MISTRAL_CODE),
    ("mistral", MISTRAL_CODE | {"type": "invalid_request_error"}),
    ("mistral", MISTRAL_CODE | {"code": None}),
    ("local", LLAMA_CPP_TYPE),
    ("local", OPENAI_CODE),
]


def _error(message: str, **fields: object) -> dict[str, object]:
    return {"error": {"message": message, **fields}}


UNRECOGNISED: list[tuple[str, int, object]] = [
    # The documented rejections that carry only a general code or type.
    (
        "anthropic",
        400,
        {"type": "error"} | _error("prompt is too long", type="invalid_request_error"),
    ),
    ("gemini", 400, _error("The input token count exceeds the maximum.", code="invalid_request")),
    (
        "local",
        400,
        _error("maximum context length", type="BadRequestError", param="input_tokens", code=400),
    ),
    # Another code, however the message reads.
    ("openai", 400, _error("context_length_exceeded", type="invalid_request_error", code=None)),
    ("openai", 400, _error("exceeds the context window", code="invalid_prompt")),
    ("mistral", 400, MISTRAL_CODE | {"type": "invalid_request_invalid_args", "code": "3051"}),
    ("mistral", 400, [MISTRAL_CODE]),
    ("mistral", 400, "3059"),
    # The right code with another status.
    ("openai", 500, OPENAI_CODE),
    ("mistral", 429, MISTRAL_CODE),
    ("local", 500, LLAMA_CPP_TYPE),
    # Another provider's code.
    ("openai", 400, LLAMA_CPP_TYPE),
    ("anthropic", 400, OPENAI_CODE),
    ("gemini", 400, OPENAI_CODE),
]


@pytest.fixture(autouse=True)
def isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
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
    ):
        monkeypatch.delenv(name, raising=False)


def tool_turn(provider: str, text: str = "done") -> Reply:
    """A report without its answer, which the tool refuses, so the run goes on."""
    body = reply(provider)
    *parent, name = ARGUMENTS[provider]
    call = at(body, tuple(parent))
    arguments = {"text": text}
    call[name] = json.dumps(arguments) if isinstance(call[name], str) else arguments
    return 200, body


def report(provider: str) -> Reply:
    """A complete report, so the run ends. Its answer is wrong, which does not matter here."""
    body = reply(provider)
    *parent, name = ARGUMENTS[provider]
    call = at(body, tuple(parent))
    answer = {
        "file": "services/accounts-api/pricing.py",
        "faulty_code": "unknown",
        "mispriced_seats": "1",
        "price_error": "too_low",
        "fixed_code": "unknown",
    }
    arguments = {"text": "done", "answer": answer}
    call[name] = json.dumps(arguments) if isinstance(call[name], str) else arguments
    return 200, body


def cut_off(provider: str) -> Reply:
    """A reply that reached the context window while it was asking for a tool."""
    body: Any = reply(provider)
    if provider == "anthropic":
        body["stop_reason"] = "model_context_window_exceeded"
    else:
        body["choices"][0]["finish_reason"] = "model_length"
    return 200, body


def play(tmp_path: Path, provider: str, *replies: Reply, late_from: int | None = None) -> Path:
    """Run both arms, giving each run the same replies in order. No other request may be sent."""
    clock = SkippingClock()
    waiting = [*enumerate(replies)] * len(RUNS)

    def handle(request: httpx2.Request) -> httpx2.Response:
        del request
        assert waiting, "an extra request was sent"
        number, (status, body) = waiting.pop(0)
        if number == late_from:
            clock.skipped += 100
        return httpx2.Response(status, json=body)

    run_experiment(
        load(tmp_path, provider),
        tmp_path / "results",
        api_key=KEY,
        base_url=BASE if provider == "local" else None,
        transport=httpx2.MockTransport(handle),
        clock=clock,
    )
    assert waiting == []
    return results(tmp_path)


def results(tmp_path: Path) -> Path:
    return tmp_path / "results" / "deadline"


def ending(root: Path, run_id: str) -> RunRecord:
    saved = RunLog(root, run_id).run_record()
    assert saved is not None
    return saved


def check_scored(root: Path, basis: str, *, turns: int, tool_calls: int) -> None:
    """Both runs stopped at the window, kept what they had seen, and can be graded again."""
    for run_id in RUNS:
        saved = ending(root, run_id)
        assert (saved.stop, saved.limit_scope, saved.limit_dimension, saved.limit_basis) == (
            "budget",
            "run",
            "context_window",
            basis,
        )
        log = RunLog(root, run_id)
        logged = [entry for entry in log.read_entries() if isinstance(entry, ModelTurn)]
        assert (len(logged), len(log.read())) == (turns, tool_calls)
        assert log.error_record() is None
    assert [outcome.task_succeeded for outcome in regrade_experiment(root)] == [False, False]
    write_report(root)
    assert (root / "runs.json").read_text(encoding="utf-8").count('"budget"') == len(RUNS)


@pytest.mark.parametrize("provider", MODELS)
def test_a_conversation_past_our_estimate_is_scored_and_the_twin_runs(
    tmp_path: Path, provider: str
) -> None:
    root = play(tmp_path, provider, tool_turn(provider, HUGE))

    check_scored(root, "estimated", turns=1, tool_calls=1)
    for run_id in RUNS:
        usage = ending(root, run_id).usage
        assert (usage.turns, usage.tool_calls, usage.tokens) == (1, 1, TURN_TOKENS)
    assert experiment_cost(root).reserved_usd == 0


@pytest.mark.parametrize("provider", ["anthropic", "mistral"])
@pytest.mark.parametrize("earlier", [0, 1])
def test_a_reply_cut_off_at_the_window_is_scored_from_its_usage(
    tmp_path: Path, provider: str, earlier: int
) -> None:
    root = play(tmp_path, provider, *[tool_turn(provider)] * earlier, cut_off(provider))

    check_scored(root, "provider", turns=earlier + 1, tool_calls=earlier)
    for run_id in RUNS:
        usage = ending(root, run_id).usage
        assert (usage.turns, usage.tokens) == (earlier + 1, TURN_TOKENS * (earlier + 1))
    assert experiment_cost(root).reserved_usd == 0


@pytest.mark.parametrize(("provider", "body"), REJECTIONS)
def test_a_later_request_rejected_as_too_long_is_scored_and_keeps_its_reservation(
    tmp_path: Path, provider: str, body: object
) -> None:
    root = play(tmp_path, provider, tool_turn(provider), (400, body))

    check_scored(root, "provider", turns=1, tool_calls=1)
    tokens, dollars = RESERVED[provider]
    for run_id in RUNS:
        usage = ending(root, run_id).usage
        (turn,) = [e for e in RunLog(root, run_id).read_entries() if isinstance(e, ModelTurn)]
        assert (usage.turns, usage.tokens) == (2, TURN_TOKENS + tokens)
        assert usage.cost_usd == turn.cost_usd + dollars
    cost = experiment_cost(root)
    assert cost.reserved_usd == dollars * len(RUNS)
    assert (cost.api_usd > 0) == (provider != "local")


@pytest.mark.parametrize(("provider", "status", "body"), UNRECOGNISED)
def test_any_other_rejection_stays_an_error(
    tmp_path: Path, provider: str, status: int, body: object
) -> None:
    with pytest.raises(Exception, match=r"."):
        play(tmp_path, provider, tool_turn(provider), (status, body))

    check_error(tmp_path, provider, turns=2, status=status)


@pytest.mark.parametrize(("provider", "body"), REJECTIONS)
def test_a_first_request_rejected_as_too_long_is_an_error(
    tmp_path: Path, provider: str, body: object
) -> None:
    with pytest.raises(Exception, match=r"."):
        play(tmp_path, provider, (400, body))

    check_error(tmp_path, provider, turns=1, status=400)


def check_error(tmp_path: Path, provider: str, *, turns: int, status: int) -> None:
    root = results(tmp_path)
    saved, error = ending(root, RUNS[0]), RunLog(root, RUNS[0]).error_record()
    assert (saved.stop, saved.limit_dimension, saved.limit_basis) == ("error", None, None)
    assert error is not None and error.status == status
    held = RESERVED[provider][0]
    assert (saved.usage.turns, saved.usage.tokens) == (turns, held + TURN_TOKENS * (turns - 1))
    assert not (root / RUNS[1]).exists()


def test_an_oversized_opening_is_refused_before_the_experiment_starts(tmp_path: Path) -> None:
    bundled = PriceCatalogue.load()
    card = bundled.lookup("local", MODELS["local"]).model_copy(update={"input_ceiling": 1000})
    lowered = bundled.merged_with(bundled.model_copy(update={"models": (card,)}))

    def never(request: httpx2.Request) -> httpx2.Response:
        pytest.fail("request reached the transport")

    with pytest.raises(ValueError, match="reserved input ceiling"):
        run_experiment(
            load(tmp_path, "local"),
            tmp_path / "results",
            api_key=KEY,
            base_url=BASE,
            transport=httpx2.MockTransport(never),
            catalogue=lowered,
        )
    assert not (tmp_path / "results").exists()


def test_a_reply_cut_off_at_the_window_after_the_deadline_ends_on_time(tmp_path: Path) -> None:
    root = play(tmp_path, "mistral", tool_turn("mistral"), cut_off("mistral"), late_from=1)

    for run_id in RUNS:
        saved = ending(root, run_id)
        assert (saved.limit_dimension, saved.limit_basis) == ("wall_time_ms", None)
    assert len(regrade_experiment(root)) == len(RUNS)


ESTIMATED = ("openai", (tool_turn("openai", HUGE),))
REJECTED = ("openai", (tool_turn("openai"), (400, OPENAI_CODE)))
CUT_OFF = ("mistral", (tool_turn("mistral"), cut_off("mistral")))
NO_LIMIT: dict[str, object] = {
    "limit_scope": None,
    "limit_dimension": None,
    "limit_basis": None,
}


@pytest.mark.parametrize(
    ("case", "changes"),
    [
        (ESTIMATED, {"limit_basis": "provider"}),
        (ESTIMATED, {"turns": 2}),
        (ESTIMATED, {"turns": 2, "tokens": TURN_TOKENS + RESERVED["openai"][0]}),
        (REJECTED, {"limit_basis": "estimated"}),
        (REJECTED, {"turns": 1}),
        (REJECTED, {"tokens": TURN_TOKENS}),
        (REJECTED, {"cost_usd": "0"}),
        (REJECTED, {"limit_dimension": "tokens", "limit_basis": None}),
        (REJECTED, {"stop": "no_report"} | NO_LIMIT),
        (CUT_OFF, {"limit_basis": "estimated"}),
        (CUT_OFF, {"limit_dimension": "tokens", "limit_basis": None}),
        (CUT_OFF, {"stop": "no_report"} | NO_LIMIT),
        (CUT_OFF, {"turns": 3}),
    ],
)
def test_an_edited_context_window_ending_is_refused(
    tmp_path: Path, case: tuple[str, tuple[Reply, ...]], changes: dict[str, object]
) -> None:
    provider, replies = case
    root = play(tmp_path, provider, *replies)
    edit_ending(root, **changes)

    with pytest.raises(ValueError, match="ending does not match the verified log"):
        regrade_experiment(root)


def test_a_run_whose_last_reply_used_no_tool_cannot_claim_a_full_window(tmp_path: Path) -> None:
    body = reply("anthropic")
    body["stop_reason"] = "end_turn"
    root = play(tmp_path, "anthropic", (200, body))
    assert ending(root, RUNS[0]).stop == "no_report"
    assert len(regrade_experiment(root)) == len(RUNS)
    edit_ending(
        root,
        stop="budget",
        limit_scope="run",
        limit_dimension="context_window",
        limit_basis="estimated",
    )

    with pytest.raises(ValueError, match="context window ending does not match the verified log"):
        regrade_experiment(root)


FULL_WINDOW: dict[str, object] = {
    "stop": "budget",
    "limit_scope": "run",
    "limit_dimension": "context_window",
}


@pytest.mark.parametrize("earlier", [0, 1])
@pytest.mark.parametrize(
    "changes",
    [
        FULL_WINDOW | {"limit_basis": "estimated"},
        FULL_WINDOW | {"limit_basis": "provider"},
        {"stop": "budget", "limit_scope": "run", "limit_dimension": "wall_time_ms"},
        {"stop": "budget", "limit_scope": "run", "limit_dimension": "turns"},
        {"stop": "no_report"},
    ],
)
def test_a_run_that_submitted_its_report_cannot_have_another_ending(
    tmp_path: Path, changes: dict[str, object], earlier: int
) -> None:
    root = play(tmp_path, "local", *[tool_turn("local")] * earlier, report("local"))
    assert ending(root, RUNS[0]).stop == "submitted"
    assert len(regrade_experiment(root)) == len(RUNS)
    if changes.get("limit_basis") == "provider":
        # A rejected request also keeps its reservation, so the charges agree too.
        held = RESERVED["local"][0]
        changes = changes | {
            "turns": earlier + 2,
            "tokens": TURN_TOKENS * (earlier + 1) + held,
            "held_tokens": held,
            "calls_without_usage": 1,
        }
    edit_ending(root, **changes)

    with pytest.raises(ValueError, match="submission ending does not match the verified log"):
        regrade_experiment(root)


def test_a_run_whose_report_was_refused_cannot_claim_it_submitted(tmp_path: Path) -> None:
    provider, replies = ESTIMATED
    root = play(tmp_path, provider, *replies)
    edit_ending(root, stop="submitted", **NO_LIMIT)

    with pytest.raises(ValueError, match="submission ending does not match the verified log"):
        regrade_experiment(root)


def test_a_worker_check_reports_a_request_rejected_as_too_long(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(f"OPENAI_API_KEY={KEY}\n", encoding="utf-8")
    replies = [tool_turn("openai"), (400, OPENAI_CODE)]

    def handle(request: httpx2.Request) -> httpx2.Response:
        del request
        status, body = replies.pop(0)
        return httpx2.Response(status, json=body)

    summary = check_worker(
        live=True,
        transport=httpx2.MockTransport(handle),
        provider="openai",
        model=MODELS["openai"],
    )

    assert "Stop: budget; limit: context_window; task passed: False" in summary
    assert replies == []
