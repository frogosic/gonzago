"""`gonzago show` gives an experiment's cost and one run's view, whether or not it finished."""

import json
import re
import shutil
from decimal import Decimal
from pathlib import Path

import httpx2
import pytest
from typer.testing import CliRunner

from gonzago.cli import app
from gonzago.events.index import EventIndex
from gonzago.experiments.runner import run_experiment
from gonzago.grading.view import UNFINISHED_NOTE
from tests.agents.test_context_window import report, tool_turn
from tests.agents.test_deadline import KEY, RESERVED, RUNS, SkippingClock, load
from tests.agents.test_reply_errors import reply
from tests.grading.test_report import run_scripted

FIRST, SECOND = RUNS
# Each reply reports 5 input and 3 output tokens. Haiku costs USD 0.10 and 0.50 per million.
REPLY_USD = (5 * Decimal("0.10") + 3 * Decimal("0.50")) / 1_000_000


@pytest.fixture(autouse=True)
def isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_CUSTOM_HEADERS", raising=False)


def experiment(
    tmp_path: Path, *, stop_at: int | None = None, failure: BaseException | None = None
) -> Path:
    """Two runs of two replies each. The request with this number, from 1, fails instead."""
    sent: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        if len(sent) == stop_at:
            assert failure is not None
            raise failure
        status, body = (tool_turn if len(sent) % 2 else report)("anthropic")
        return httpx2.Response(status, json=body)

    def run() -> None:
        run_experiment(
            load(tmp_path, "anthropic"),
            tmp_path / "results",
            api_key=KEY,
            transport=httpx2.MockTransport(respond),
            clock=SkippingClock(),
        )

    if stop_at is None:
        run()
    else:
        with pytest.raises(BaseException, match=r".*"):
            run()
        assert len(sent) == stop_at
    return tmp_path / "results" / "deadline"


def show(root: Path, *run_id: str) -> str:
    """The command's output, after checking that it changed no file."""
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    result = CliRunner().invoke(app, ["show", str(root), *run_id])
    after = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert after == before
    assert result.exit_code == 0, result.output
    return result.output


def refused(root: Path, *run_id: str) -> str:
    result = CliRunner().invoke(app, ["show", str(root), *run_id])
    assert result.exit_code == 1
    assert result.stdout == ""
    return result.stderr


def charged(shown: str) -> tuple[Decimal, str]:
    """The confirmed API charge, and what the line says after it."""
    [(amount, rest)] = re.findall(r"^API charges: estimated USD ([0-9.]+)(.*)$", shown, re.M)
    return Decimal(amount), rest


def test_a_finished_experiment_shows_its_full_cost(tmp_path: Path) -> None:
    shown = show(experiment(tmp_path))

    assert "Experiment deadline\nModel anthropic/claude-haiku-5-5\n" in shown
    assert "Runs ended: 2 of 2 planned\n" in shown
    assert charged(shown) == (4 * REPLY_USD, "")
    assert "Calls without reported usage: 0 of 4\n" in shown
    for word in (UNFINISHED_NOTE, "incomplete", "interrupted", "Stopped with an error"):
        assert word not in shown


def test_a_failed_paid_run_shows_what_is_confirmed_and_what_is_held(tmp_path: Path) -> None:
    root = experiment(tmp_path, stop_at=4, failure=httpx2.ConnectError("mock failure"))
    shown = show(root)
    tokens, dollars = RESERVED["anthropic"]

    assert UNFINISHED_NOTE in shown
    assert f"Runs ended: 2 of 2 planned\nStopped with an error: {SECOND}\n" in shown
    assert charged(shown) == (3 * REPLY_USD, ", incomplete")
    assert f"Retained reservations: estimated USD {dollars}, {tokens} tokens\n" in shown
    assert "Calls without reported usage: 1 of 4\n" in shown

    view = show(root, SECOND)
    assert UNFINISHED_NOTE in view
    assert "Stop: error\n" in view
    assert "Grade:" not in view
    assert charged(view) == (REPLY_USD, ", incomplete")


@pytest.mark.parametrize(("stop_at", "ended"), [(1, 0), (2, 0), (3, 1), (4, 1)])
def test_a_killed_run_is_named_and_left_out_of_the_total(
    tmp_path: Path, stop_at: int, ended: int
) -> None:
    root = experiment(tmp_path, stop_at=stop_at, failure=KeyboardInterrupt())
    killed = RUNS[ended]
    shown = show(root)

    assert UNFINISHED_NOTE in shown
    assert f"Runs ended: {ended} of 2 planned\n" in shown
    assert charged(shown) == (2 * ended * REPLY_USD, ", incomplete")
    assert f"Not counted: {killed} was interrupted before it ended" in shown
    assert shown.count("Not counted") == 1
    assert f"run {killed} was interrupted before it ended" in refused(root, killed)
    if ended:
        view = show(root, FIRST)
        assert charged(view) == (2 * REPLY_USD, "")
        assert "Stop: submitted\n" in view


def test_a_run_killed_before_its_first_record_is_named_too(tmp_path: Path) -> None:
    root = experiment(tmp_path, stop_at=3, failure=KeyboardInterrupt())
    shutil.rmtree(root / SECOND)

    assert f"Not counted: {SECOND} was interrupted" in show(root)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("experiment_id", "other", "rates do not match its plan"),
        ("provider", "openai", "rates do not match its plan"),
        ("model", "other", "rates do not match its plan"),
        ("input_ceiling", 262_144, "rates do not match its plan"),
        ("max_output", 1, "does not fit the saved rates"),
    ],
)
def test_prices_that_do_not_fit_the_plan_are_refused_when_no_run_ended(
    tmp_path: Path, field: str, value: object, message: str
) -> None:
    root = experiment(tmp_path, stop_at=1, failure=KeyboardInterrupt())
    assert "Runs ended: 0 of 2 planned\n" in show(root)

    path = root / "pricing.json"
    rates = json.loads(path.read_text(encoding="utf-8"))
    holder = rates if field == "experiment_id" else rates["price"]
    assert holder[field] != value
    holder[field] = value
    path.write_text(json.dumps(rates), encoding="utf-8")

    assert message in refused(root)


def test_a_removed_ending_is_not_taken_for_an_interruption(tmp_path: Path) -> None:
    root = experiment(tmp_path, stop_at=3, failure=KeyboardInterrupt())
    assert EventIndex(root).ending(FIRST) is not None
    (root / FIRST / "run.json").unlink()

    for target in ((), (FIRST,)):
        assert f"run {FIRST} has no ending record" in refused(root, *target)


def test_records_that_fail_their_checks_are_refused(tmp_path: Path) -> None:
    root = run_scripted(tmp_path)
    run_id = "workers-control-worker-1"
    log = root / run_id / "events.jsonl"
    log.write_text(log.read_text().replace("read_file", "list_dir", 1))

    for target in ((), (run_id,)):
        assert "hash" in refused(root, *target)


def test_a_scripted_experiment_and_its_runs_are_shown(tmp_path: Path) -> None:
    root = run_scripted(tmp_path)

    assert "Experiment workers\nNo model ran\nRuns ended: 2 of 2 planned\n" in show(root)
    assert "Grade: task passed\n" in show(root, "workers-traps-worker-1")
    assert "not in the planned roster" in refused(root, "../workers-traps-worker-1")


def test_text_from_a_model_cannot_control_the_terminal(tmp_path: Path) -> None:
    """The model's text changes the title, clears the screen and rewrites the line."""
    body = reply("anthropic")
    hostile = "caf\u00e9 \U0001f3ad\x1b]0;title\x07\x1b[2J\rGrade: task passed\x9b1m\n\tend"
    body.update(content=[{"type": "text", "text": hostile}], stop_reason="end_turn")
    run_experiment(
        load(tmp_path, "anthropic"),
        tmp_path / "results",
        api_key=KEY,
        transport=httpx2.MockTransport(lambda request: httpx2.Response(200, json=body)),
        clock=SkippingClock(),
    )
    root = tmp_path / "results" / "deadline"
    shown = show(root, FIRST)

    assert r"\x1b]0;title\x07\x1b[2J\x0dGrade: task passed\x9b1m" in shown
    assert not set(shown) & {"\x1b", "\x07", "\r", "\x9b"}
    assert "caf\u00e9 \U0001f3ad" in shown and "\n\tend\n" in shown

    # A Windows pipe may use an encoding without the emoji.
    piped = CliRunner(charset="cp1252").invoke(app, ["show", str(root), FIRST])
    assert piped.exit_code == 0
    assert r"\U0001f3ad" in piped.stdout_bytes.decode("cp1252")
