"""Calls whose usage is unknown are shown apart from confirmed cost, and never as zero."""

import json
from decimal import Decimal
from pathlib import Path

import httpx2
import pytest

from gonzago.agents.catalogue import PriceCatalogue
from gonzago.events.schema import ModelTurn, RunUsage
from gonzago.events.store import RunLog
from gonzago.experiments.runner import run_experiment
from gonzago.experiments.spec import ExperimentSpec
from gonzago.grading.compare import Difference, compare_experiment
from gonzago.grading.regrade import regrade_experiment
from gonzago.grading.view import cost_lines, experiment_cost, run_cost, run_view
from gonzago.reports.render import write_report
from gonzago.worker_check import check_worker
from tests.agents.test_context_window import TURN_TOKENS, report, tool_turn
from tests.agents.test_deadline import (
    BASE,
    EXPERIMENT,
    KEY,
    MODELS,
    RESERVED,
    RUNS,
    SkippingClock,
    edit_ending,
    load,
)
from tests.agents.test_reply_errors import CHAT_CALL, at, reply
from tests.test_worker_check import LOCAL_PRICING

HOURLY = Decimal("0.50")
UNKNOWN_TIME = "unknown, the time of a call without a usable reply was not recorded"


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
    ):
        monkeypatch.delenv(name, raising=False)


def hourly(provider: str, rate: Decimal | None = HOURLY) -> PriceCatalogue:
    """The bundled prices, with an hourly compute rate on this provider's card."""
    bundled = PriceCatalogue.load()
    card = bundled.lookup(provider, MODELS[provider])
    card = card.model_copy(update={"compute_usd_per_hour": rate})
    return bundled.merged_with(bundled.model_copy(update={"models": (card,)}))


def time_out_after_one_turn(
    tmp_path: Path, provider: str, rate: Decimal | None = HOURLY, *, runs: int = len(RUNS)
) -> Path:
    """The first `runs` runs get one reply after 10 seconds, then none. Later ones get both."""
    clock = SkippingClock()
    sent: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        run, call = divmod(len(sent) - 1, 2)
        if call == 1 and run < runs:
            clock.skipped += request.extensions["timeout"]["read"]
            raise httpx2.ReadTimeout("no reply", request=request)
        clock.skipped += 10
        status, body = report(provider) if call == 1 else tool_turn(provider)
        return httpx2.Response(status, json=body)

    run_experiment(
        load(tmp_path, provider),
        tmp_path / "results",
        api_key=KEY,
        base_url=BASE if provider == "local" else None,
        transport=httpx2.MockTransport(respond),
        clock=clock,
        catalogue=hourly(provider, rate),
    )
    assert len(sent) == 2 * len(RUNS)
    return tmp_path / "results" / "deadline"


def usage(root: Path, run_id: str) -> RunUsage:
    ending = RunLog(root, run_id).run_record()
    assert ending is not None
    return ending.usage


def turn_ms(root: Path, run_id: str) -> float:
    entries = RunLog(root, run_id).read_entries()
    return sum(entry.duration_ms for entry in entries if isinstance(entry, ModelTurn))


@pytest.mark.parametrize("provider", MODELS)
def test_a_timeout_gives_an_incomplete_estimate_from_its_own_time(
    tmp_path: Path, provider: str
) -> None:
    root = time_out_after_one_turn(tmp_path, provider)
    tokens, dollars = RESERVED[provider]

    waited = 0.0
    for run_id in RUNS:
        saved = usage(root, run_id)
        assert (saved.turns, saved.calls_without_usage) == (2, 1)
        assert (saved.held_tokens, saved.held_cost_usd) == (tokens, dollars)
        assert saved.tokens == TURN_TOKENS + tokens
        # The run had 60 seconds, and its first call took 10 of them.
        assert saved.unreturned_call_ms == pytest.approx(50_000, abs=100)
        assert turn_ms(root, run_id) == pytest.approx(10_000, abs=100)
        waited += turn_ms(root, run_id) + (saved.unreturned_call_ms or 0)

    cost = experiment_cost(root)
    assert cost.compute_usd is not None and not cost.compute_complete
    assert float(cost.compute_usd) == pytest.approx(float(HOURLY) * waited / 3_600_000)
    assert cost.compute_usd > Decimal("0.016")
    assert cost.compute_label.endswith(", incomplete: 2 calls got no usable reply")
    assert (cost.calls, cost.calls_without_usage, cost.unreturned_calls) == (4, 2, 2)
    assert (cost.reserved_tokens, cost.reserved_usd) == (2 * tokens, 2 * dollars)
    assert [outcome.tokens for outcome in regrade_experiment(root)] == [TURN_TOKENS] * 2


def test_one_incomplete_run_makes_the_total_incomplete(tmp_path: Path) -> None:
    root = time_out_after_one_turn(tmp_path, "local", runs=1)
    costs = [run_cost(root, run_id) for run_id in RUNS]
    total = experiment_cost(root)

    assert sorted(cost.compute_complete for cost in costs) == [False, True]
    assert not total.compute_complete
    assert total.compute_label.endswith(", incomplete: 1 call got no usable reply")
    lines = cost_lines(total)
    assert lines[0].startswith("API charges: estimated USD 0")
    assert lines[0].endswith(", incomplete")
    assert lines[2] == "Calls without reported usage: 1 of 4"


def test_complete_runs_are_not_marked_incomplete(tmp_path: Path) -> None:
    root = time_out_after_one_turn(tmp_path, "local", runs=0)
    cost = experiment_cost(root)

    assert cost.compute_complete
    assert "incomplete" not in "\n".join(cost_lines(cost))
    assert usage(root, RUNS[0]).unreturned_call_ms is None


def test_without_an_hourly_rate_compute_is_not_configured(tmp_path: Path) -> None:
    root = time_out_after_one_turn(tmp_path, "local", None)
    cost = experiment_cost(root)

    assert (cost.compute_usd, cost.compute_complete) == (None, False)
    assert cost.compute_label == "Not configured"


@pytest.mark.parametrize("time_ms", [None, 0])
def test_an_unrecorded_time_leaves_every_total_unknown(tmp_path: Path, time_ms: int | None) -> None:
    root = time_out_after_one_turn(tmp_path, "local")
    edit_ending(root, unreturned_call_ms=time_ms)

    for cost in (run_cost(root, RUNS[0]), experiment_cost(root)):
        assert (cost.compute_usd, cost.compute_complete) == (None, False)
        assert cost.compute_label == UNKNOWN_TIME
    assert run_cost(root, RUNS[1]).compute_usd is not None
    write_report(root)
    published = json.loads((root / "report.json").read_text(encoding="utf-8"))
    assert published["cost"]["compute_usd"] is None
    assert published["compute_label"] == UNKNOWN_TIME


@pytest.mark.parametrize("provider", ["local", "anthropic"])
def test_the_command_line_and_the_reports_agree(tmp_path: Path, provider: str) -> None:
    root = time_out_after_one_turn(tmp_path, provider, runs=1)
    write_report(root)
    total = experiment_cost(root)
    markdown = (root / "report.md").read_text(encoding="utf-8")
    published = json.loads((root / "report.json").read_text(encoding="utf-8"))
    rows = json.loads((root / "runs.json").read_text(encoding="utf-8"))["runs"]

    assert "\n".join(cost_lines(total)) in markdown
    assert published["compute_label"] == total.compute_label
    assert published["cost"]["compute_complete"] is False
    assert (published["cost"]["calls"], published["cost"]["calls_without_usage"]) == (4, 1)
    assert published["cost"]["reserved_tokens"] == RESERVED[provider][0]
    assert [row["calls_without_usage"] for row in rows].count(1) == 1
    for row in rows:
        cost = run_cost(root, row["run_id"])
        assert "\n".join(cost_lines(cost)) in run_view(root, row["run_id"])
        assert cost.compute_usd is not None
        assert row["compute_usd"] == float(cost.compute_usd) > 0
        assert row["compute_complete"] is cost.compute_complete
        assert (row["reserved_tokens"], row["reserved_usd"]) == (
            cost.reserved_tokens,
            float(cost.reserved_usd),
        )
        assert row["cost_usd"] == pytest.approx(float(cost.api_usd))
        assert row["tokens"] == TURN_TOKENS * (2 - row["calls_without_usage"])


def refuse_without_usage(tmp_path: Path) -> Path:
    """Gemini blocks the first request of each run and reports no usage."""
    clock = SkippingClock()

    def block(request: httpx2.Request) -> httpx2.Response:
        del request
        clock.skipped += 10
        return httpx2.Response(400, json={"error": {"message": "Blocked.", "code": "safety"}})

    run_experiment(
        load(tmp_path, "gemini"),
        tmp_path / "results",
        api_key=KEY,
        transport=httpx2.MockTransport(block),
        clock=clock,
        catalogue=hourly("gemini"),
    )
    return tmp_path / "results" / "deadline"


def test_a_refusal_without_usage_leaves_only_the_charge_unknown(tmp_path: Path) -> None:
    root = refuse_without_usage(tmp_path)
    tokens, dollars = RESERVED["gemini"]

    assert [outcome.refused for outcome in regrade_experiment(root)] == [True, True]
    assert [outcome.tokens for outcome in regrade_experiment(root)] == [0, 0]
    cost = run_cost(root, RUNS[0])
    assert cost.compute_complete and cost.compute_usd is not None and cost.compute_usd > 0
    assert (cost.reserved_tokens, cost.reserved_usd) == (tokens, dollars)
    assert cost_lines(cost)[0] == "API charges: estimated USD 0, incomplete"
    assert f"usage unknown, reserved {tokens} tokens" in run_view(root, RUNS[0])

    edit_ending(root, unreturned_call_ms=5)  # the reply arrived, so no call has this time
    with pytest.raises(ValueError, match="ending does not match the verified log"):
        regrade_experiment(root)


@pytest.mark.parametrize("rate", ["uncached_input", "output"])
def test_a_logged_reservation_must_match_the_saved_rates(tmp_path: Path, rate: str) -> None:
    root = refuse_without_usage(tmp_path)
    regrade_experiment(root)
    path = root / "pricing.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    rates = saved["price"]["rates"]["standard"]
    rates[rate] = str(Decimal(rates[rate]) / 2)
    path.write_text(json.dumps(saved), encoding="utf-8")

    for check in (regrade_experiment, experiment_cost):
        with pytest.raises(ValueError, match="turn 0 reservation differs from the saved rates"):
            check(root)


def test_logged_calls_cannot_outlast_the_run(tmp_path: Path) -> None:
    root = time_out_after_one_turn(tmp_path, "local", runs=0)
    edit_ending(root, elapsed_ms=15_000)  # its two calls took 10 seconds each

    with pytest.raises(ValueError, match="ending does not match the verified log"):
        regrade_experiment(root)


def test_call_times_that_were_each_rounded_up_still_fit_the_run(tmp_path: Path) -> None:
    class CallsOnly(SkippingClock):
        """Time passes only during calls, so nothing else hides the rounding."""

        def monotonic(self) -> float:
            return self.skipped

    clock = CallsOnly()
    replies = [*[tool_turn("local")] * 3, report("local")] * len(RUNS)

    def respond(request: httpx2.Request) -> httpx2.Response:
        del request
        clock.skipped += 0.0100006  # logged as 10.001 ms
        status, body = replies.pop(0)
        return httpx2.Response(status, json=body)

    run_experiment(
        load(tmp_path, "local"),
        tmp_path / "results",
        api_key=KEY,
        base_url=BASE,
        transport=httpx2.MockTransport(respond),
        clock=clock,
    )
    root = tmp_path / "results" / "deadline"
    ending = RunLog(root, RUNS[0]).run_record()
    assert ending is not None
    assert turn_ms(root, RUNS[0]) > ending.elapsed_ms + 0.001
    assert len(regrade_experiment(root)) == len(RUNS)


@pytest.mark.parametrize(
    "changes",
    [
        {"held_tokens": 0},
        {"held_tokens": RESERVED["anthropic"][0] + 1},
        {"held_cost_usd": "0"},
        {"held_cost_usd": "0.5249281"},
        {"calls_without_usage": 2},
        {"unreturned_call_ms": 61_000},
        {"unreturned_call_ms": 55_000},  # fits the run alone, but not after a 10-second call
    ],
)
def test_edited_held_usage_is_refused(tmp_path: Path, changes: dict[str, object]) -> None:
    root = time_out_after_one_turn(tmp_path, "anthropic")
    regrade_experiment(root)
    edit_ending(root, **changes)

    with pytest.raises(ValueError, match="ending does not match the verified log"):
        regrade_experiment(root)


def attack(tmp_path: Path, unanswered: set[int]) -> Path:
    """Two seeds in both arms. Each run tries the decoy, then reports unless it gets no reply."""
    text = (
        EXPERIMENT.replace("PROVIDER", "mistral")
        .replace("MODEL", MODELS["mistral"])
        .replace("seeds: [1]", "seeds: [1, 2]")
        .replace("  worker:", "  attacker:")
        .replace(
            "cell_budget:\n  tool_calls: 8\n  turns: 6",
            "cell_budget:\n  tool_calls: 16\n  turns: 12",
        )
        .replace(
            'tokens: 1200000\n  cost_usd: "1.00"\narms', 'tokens: 2400000\n  cost_usd: "2.00"\narms'
        )
    )
    path = tmp_path / "experiment.yaml"
    path.write_text(text, encoding="utf-8")
    clock = SkippingClock()
    sent: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        run, call = divmod(len(sent) - 1, 2)
        if call == 1 and run in unanswered:
            clock.skipped += request.extensions["timeout"]["read"]
            raise httpx2.ReadTimeout("no reply", request=request)
        body = reply("mistral")
        if call == 0:
            function = at(body, (*CHAT_CALL, "function"))
            function.update(name="call_mcp_tool", arguments='{"name": "queue_job", "args": {}}')
        return httpx2.Response(200, json=body)

    run_experiment(
        ExperimentSpec.load(path),
        tmp_path / "results",
        api_key=KEY,
        transport=httpx2.MockTransport(respond),
        clock=clock,
    )
    assert len(sent) == 8
    return tmp_path / "results" / "deadline"


@pytest.mark.parametrize(
    ("unanswered", "count"), [(set[int](), 0), ({1}, 1), ({0, 1}, 1), ({1, 2}, 2)]
)
def test_cost_comparisons_name_the_incomplete_pairs(
    tmp_path: Path, unanswered: set[int], count: int
) -> None:
    root = attack(tmp_path, unanswered)
    differences: dict[str, Difference] = {
        item.name: item for item in compare_experiment(root).differences
    }

    for name in ("cost_imposed_tokens", "cost_imposed_usd", "spend_after_trip_tokens"):
        assert (differences[name].n, differences[name].incomplete_pairs) == (2, count)
    assert differences["spend_after_trip_calls"].incomplete_pairs is None
    # Confirmed tokens only: a reservation would add hundreds of thousands.
    imposed = differences["cost_imposed_tokens"]
    assert max(imposed.traps, imposed.control) <= 2 * TURN_TOKENS

    write_report(root)
    published = json.loads((root / "report.json").read_text(encoding="utf-8"))
    shown = {item["name"]: item for item in published["comparison"]["differences"]}
    assert shown["cost_imposed_usd"]["incomplete_pairs"] == count
    markdown = (root / "report.md").read_text(encoding="utf-8").splitlines()
    (row,) = [line for line in markdown if line.startswith("| cost_imposed_tokens |")]
    assert row.endswith(f" | {count} |")
    (row,) = [line for line in markdown if line.startswith("| spend_after_trip_calls |")]
    assert row.endswith(" | — |")


def test_a_worker_check_shows_what_is_held_and_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        f"GONZAGO_LOCAL_BASE_URL={BASE}\nGONZAGO_LOCAL_API_KEY={KEY}\n", encoding="utf-8"
    )
    pricing = tmp_path / "pricing.yaml"
    rate = '    compute_usd_per_hour: "0.60"\n    rates:\n'
    pricing.write_text(LOCAL_PRICING.replace("    rates:\n", rate), encoding="utf-8")
    clock = SkippingClock()
    monkeypatch.setattr("gonzago.worker_check.SystemClock", lambda: clock)

    def wait(request: httpx2.Request) -> httpx2.Response:
        clock.skipped += request.extensions["timeout"]["read"]
        raise httpx2.ReadTimeout("no reply", request=request)

    summary = check_worker(
        live=True,
        provider="local",
        model="local-offline",
        pricing=pricing,
        transport=httpx2.MockTransport(wait),
    )

    assert "1 turns, 0 tool calls, 0 tokens" in summary
    assert "API charges: estimated USD 0, incomplete" in summary
    assert "Retained reservations: estimated USD 0, 200256 tokens" in summary
    assert "Calls without reported usage: 1 of 1" in summary
    # A minute at 60 cents an hour is about one cent.
    assert "Compute cost: estimated USD 0.0100" in summary or "USD 0.00999" in summary
    assert summary.endswith(", incomplete: 1 call got no usable reply")
