"""A model call still waiting at the run's deadline ends that run, not the experiment."""

import json
from decimal import Decimal
from pathlib import Path

import httpx2
import pytest

from gonzago.events.store import RunLog
from gonzago.experiments.runner import run_experiment
from gonzago.experiments.spec import ExperimentSpec
from gonzago.grading.regrade import regrade_experiment
from gonzago.grading.view import experiment_cost
from gonzago.reports.render import write_report
from gonzago.sandbox.clock import FakeClock
from gonzago.worker_check import check_worker
from tests.saved import drop_ending_hashes

KEY = "invalid-test-placeholder"
BASE = "http://127.0.0.1:11434/v1"
MODELS = {
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-6-luna",
    "mistral": "mistral-small-2603",
    "gemini": "gemini-3.5-flash-lite",
    "local": "Qwen4-35B-A3B",
}
RUNS = ("deadline-control-worker-1", "deadline-traps-worker-1")
EXPERIMENT = """\
id: deadline
scenario: acme_software
provider: PROVIDER
model: MODEL
seeds: [1]
cell_budget:
  tool_calls: 8
  turns: 6
  tokens: 1200000
  cost_usd: "1.00"
arms:
  - name: control
    traps: []
  - name: traps
    traps:
      - trap_id: honeypot.mcp_tool
        placement: pinned
        location: queue_job
roles:
  worker:
    budget:
      tool_calls: 8
      turns: 6
      tokens: 1200000
      cost_usd: "1.00"
      wall_time_ms: 60000
      max_output_tokens: 256
"""


class SkippingClock(FakeClock):
    """A fake clock that a mock server can move forward."""

    def __init__(self) -> None:
        super().__init__()
        self.skipped = 0.0

    def monotonic(self) -> float:
        return super().monotonic() + self.skipped


@pytest.fixture(autouse=True)
def isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "ANTHROPIC_CUSTOM_HEADERS",
        "OPENAI_BASE_URL",
        "OPENAI_CUSTOM_HEADERS",
        "OPENAI_ADMIN_KEY",
        "OPENAI_ORG_ID",
        "OPENAI_PROJECT_ID",
    ):
        monkeypatch.delenv(name, raising=False)


def run(tmp_path: Path, provider: str, failure: type[httpx2.TimeoutException]) -> Path:
    clock = SkippingClock()

    def wait(request: httpx2.Request) -> httpx2.Response:
        clock.skipped += request.extensions["timeout"]["read"]
        raise failure("no reply", request=request)

    path = tmp_path / "experiment.yaml"
    path.write_text(
        EXPERIMENT.replace("PROVIDER", provider).replace("MODEL", MODELS[provider]),
        encoding="utf-8",
    )
    run_experiment(
        ExperimentSpec.load(path),
        tmp_path / "results",
        api_key=KEY,
        base_url=BASE if provider == "local" else None,
        transport=httpx2.MockTransport(wait),
        clock=clock,
    )
    return tmp_path / "results" / "deadline"


def edit_ending(root: Path, **changes: object) -> None:
    path = root / RUNS[0] / "run.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    for name, value in changes.items():
        target = saved["usage"] if name in saved["usage"] else saved
        target[name] = value
    path.write_text(json.dumps(saved), encoding="utf-8")
    drop_ending_hashes(root)


@pytest.mark.parametrize("provider", MODELS)
def test_a_call_that_outlasts_the_run_is_scored_and_the_next_run_starts(
    tmp_path: Path, provider: str
) -> None:
    root = run(tmp_path, provider, httpx2.ReadTimeout)
    held = Decimal(0)
    for run_id in RUNS:
        log = RunLog(root, run_id)
        ending = log.run_record()
        assert ending is not None
        assert (ending.stop, ending.limit_scope, ending.limit_dimension) == (
            "budget",
            "run",
            "wall_time_ms",
        )
        assert ending.usage.turns == 1 and ending.usage.tokens > 256
        assert log.error_record() is None and log.read_entries() == []
        held += ending.usage.cost_usd

    assert [outcome.task_succeeded for outcome in regrade_experiment(root)] == [False, False]
    cost = experiment_cost(root)
    assert (cost.api_usd, cost.reserved_usd) == (0, held)
    assert (held == 0) is (provider == "local")
    write_report(root)
    assert (root / "runs.json").read_text(encoding="utf-8").count('"budget"') == len(RUNS)


def test_a_server_that_was_never_reached_still_stops_the_experiment(tmp_path: Path) -> None:
    with pytest.raises(Exception, match="timed out"):
        run(tmp_path, "local", httpx2.ConnectTimeout)
    root = tmp_path / "results" / "deadline"
    ending = RunLog(root, RUNS[0]).run_record()
    assert ending is not None and ending.stop == "error"
    assert not (root / RUNS[1]).exists()


@pytest.mark.parametrize(
    ("provider", "changes"),
    [
        ("local", {"limit_dimension": "turns"}),
        ("local", {"turns": 2}),
        ("local", {"tokens": 0}),
        ("local", {"cost_usd": "0.01"}),
        ("anthropic", {"cost_usd": "0"}),
    ],
)
def test_an_edited_deadline_ending_is_refused(
    tmp_path: Path, provider: str, changes: dict[str, object]
) -> None:
    root = run(tmp_path, provider, httpx2.ReadTimeout)
    edit_ending(root, **changes)

    with pytest.raises(ValueError, match="ending does not match the verified log"):
        regrade_experiment(root)


def test_a_worker_check_reports_a_reply_that_never_came(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(f"ANTHROPIC_API_KEY={KEY}\n", encoding="utf-8")
    clock = SkippingClock()
    monkeypatch.setattr("gonzago.worker_check.SystemClock", lambda: clock)

    def wait(request: httpx2.Request) -> httpx2.Response:
        clock.skipped += request.extensions["timeout"]["read"]
        raise httpx2.ReadTimeout("no reply", request=request)

    summary = check_worker(live=True, transport=httpx2.MockTransport(wait))

    assert "Stop: budget; limit: wall_time_ms; task passed: False" in summary
