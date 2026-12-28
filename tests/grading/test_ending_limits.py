"""A saved ending must fit the run's planned budget and what its provider can report."""

from collections.abc import Mapping
from pathlib import Path

import pytest

from gonzago.agents.adapter import adapter_for
from gonzago.agents.scripted import WorkerTools
from gonzago.experiments.spec import ExperimentSpec
from gonzago.grading.regrade import regrade_experiment
from gonzago.grading.view import experiment_cost
from gonzago.scenarios.acme_software.scenario import AcmeSoftware
from gonzago.scenarios.acme_software.workers import WORKERS
from gonzago.scenarios.base import WorkerScript
from tests.agents.test_context_window import (
    HUGE,
    REJECTIONS,
    Reply,
    batch,
    budget_stop,
    ending,
    one_more_call,
    play,
    tool_turn,
)
from tests.agents.test_deadline import EXPERIMENT, MODELS, RESERVED, RUNS, edit_ending
from tests.grading import test_regrade
from tests.grading.test_unknown_usage import time_out_after_one_turn

MISMATCH = "ending does not match"
SPENT = ("tool_calls", "turns", "tokens", "cost_usd")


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


def run_out(tmp_path: Path, dimension: str) -> tuple[Path, str]:
    """Each run finishes a reply's tools with too little of one budget left for another call."""
    provider = "mistral" if dimension == "tool_calls" else "openai"
    replies: list[Reply] = [tool_turn(provider)]
    text = EXPERIMENT.replace("PROVIDER", provider).replace("MODEL", MODELS[provider])
    tokens, dollars = RESERVED[provider]
    if dimension == "tool_calls":
        replies = [batch(provider, 8)]
    elif dimension == "turns":
        replies *= 6
    elif dimension == "tokens":
        # One token too few to reserve a second call after the first one's eight.
        text = text.replace("tokens: 1200000", f"tokens: {tokens + 7}")
    else:
        text = text.replace('cost_usd: "1.00"', f'cost_usd: "{dollars}"')
    path = tmp_path / "experiment.yaml"
    path.write_text(text, encoding="utf-8")
    root = play(tmp_path, provider, *replies, spec=ExperimentSpec.load(path))
    saved = ending(root, RUNS[0])
    assert (saved.stop, saved.limit_dimension) == ("budget", dimension)
    assert len(regrade_experiment(root)) == len(RUNS)
    return root, provider


@pytest.mark.parametrize("stop", ["budget", "error"])
@pytest.mark.parametrize("dimension", SPENT)
def test_a_run_without_budget_for_another_call_cannot_hold_one(
    tmp_path: Path, dimension: str, stop: str
) -> None:
    root, provider = run_out(tmp_path, dimension)
    changes = budget_stop("wall_time_ms") | {"elapsed_ms": 60_000}
    if stop == "error":
        changes = {"stop": "error", "limit_scope": None, "limit_dimension": None}
    edit_ending(root, **changes, **one_more_call(root, provider))

    with pytest.raises(ValueError, match=MISMATCH):
        experiment_cost(root)


@pytest.mark.parametrize("dimension", SPENT)
def test_a_run_out_of_budget_cannot_claim_another_limit(tmp_path: Path, dimension: str) -> None:
    root, _ = run_out(tmp_path, dimension)
    others = [budget_stop(name) for name in SPENT if name != dimension]
    others += [budget_stop("context_window", "estimated"), budget_stop("wall_time_ms")]
    others += [budget_stop(dimension) | {"limit_scope": "experiment"}]

    for changes in others:
        edit_ending(root, **changes)
        with pytest.raises(ValueError, match=MISMATCH):
            regrade_experiment(root)
    edit_ending(root, **budget_stop(dimension))
    assert len(regrade_experiment(root)) == len(RUNS)


@pytest.mark.parametrize("dimension", SPENT)
def test_a_run_with_budget_left_cannot_claim_it_ran_out(tmp_path: Path, dimension: str) -> None:
    root = play(tmp_path, "openai", tool_turn("openai", HUGE))
    assert ending(root, RUNS[0]).limit_dimension == "context_window"
    edit_ending(root, **budget_stop(dimension))

    with pytest.raises(ValueError, match=MISMATCH):
        regrade_experiment(root)


def test_unfinished_tools_need_a_spent_tool_budget(tmp_path: Path) -> None:
    root = play(tmp_path, "local", batch("local", 2), late_from=0)
    edit_ending(root, **budget_stop("tool_calls"))

    with pytest.raises(ValueError, match=MISMATCH):
        regrade_experiment(root)


def test_a_wall_time_stop_needs_the_time_to_have_passed(tmp_path: Path) -> None:
    root = time_out_after_one_turn(tmp_path, "local")
    edit_ending(root, elapsed_ms=59_999.5, unreturned_call_ms=40_000)
    assert len(regrade_experiment(root)) == len(RUNS)
    edit_ending(root, elapsed_ms=59_999)

    with pytest.raises(ValueError, match=MISMATCH):
        regrade_experiment(root)


@pytest.mark.parametrize("provider", ["anthropic", "gemini"])
def test_a_timeout_cannot_become_a_rejection_the_provider_has_no_code_for(
    tmp_path: Path, provider: str
) -> None:
    root = time_out_after_one_turn(tmp_path, provider)
    assert len(regrade_experiment(root)) == len(RUNS)
    edit_ending(root, **budget_stop("context_window", "provider"))

    with pytest.raises(ValueError, match="context window ending does not match"):
        regrade_experiment(root)


def test_the_adapters_say_which_providers_have_a_code_for_it() -> None:
    known = {provider for provider in MODELS if adapter_for(provider).recognises_too_long}
    assert known == {provider for provider, _ in REJECTIONS}


@pytest.mark.parametrize("calls", [1, 9])
def test_a_script_ends_on_its_limit_only_when_it_reached_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: int
) -> None:
    def look(tools: WorkerTools) -> None:
        for _ in range(calls):
            tools.call("list_dir", {"path": "."})

    def scripts(scenario: AcmeSoftware) -> Mapping[str, WorkerScript]:
        del scenario
        return dict.fromkeys(WORKERS, look)

    monkeypatch.setattr(AcmeSoftware, "workers", scripts)
    root = test_regrade.run_scripted(tmp_path)
    assert len(regrade_experiment(root)) == 2
    no_report = {"stop": "no_report", "limit_scope": None, "limit_dimension": None}
    changes = budget_stop("tool_calls") if calls == 1 else no_report
    edit_ending(root, "workers-control-worker-1", **changes)

    with pytest.raises(ValueError, match=MISMATCH):
        regrade_experiment(root)
