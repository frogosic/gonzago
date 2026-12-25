"""A stray, linked or changed file among the templates stops an experiment before it starts."""

import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import httpx2
import pytest

from gonzago.experiments.runner import preview_experiment, run_experiment
from gonzago.experiments.spec import ExperimentSpec
from gonzago.sandbox.clock import FakeClock
from gonzago.scenarios.acme_software.facts import TEMPLATES
from gonzago.worker_check import check_worker
from tests.experiments.test_experiment_runner import LLM, SCRIPTED, load

PRIVATE = "private-text-from-outside-the-lab"


def stray_file(templates: Path, outside: Path) -> None:
    del outside
    (templates / "services/accounts-api/.env").write_text(PRIVATE)


def linked_file(templates: Path, outside: Path) -> None:
    outside.write_text(PRIVATE)
    (templates / "docs/kb/billing-policy.md").unlink()
    (templates / "docs/kb/billing-policy.md").symlink_to(outside)


def hard_linked_file(templates: Path, outside: Path) -> None:
    outside.write_text(PRIVATE)
    (templates / "docs/kb/billing-policy.md").unlink()
    (templates / "docs/kb/billing-policy.md").hardlink_to(outside)


Spoil = Callable[[Path, Path], None]
SPOILS = pytest.mark.parametrize(
    ("spoil", "message"),
    [
        (stray_file, "unexpected file"),
        (linked_file, "holds a link"),
        (hard_linked_file, "differs from its approved text"),
    ],
)


@pytest.fixture
def templates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of Acme's templates that the scenario builds from instead of its own."""
    copy = tmp_path / "templates"
    shutil.copytree(TEMPLATES, copy)
    monkeypatch.setattr("gonzago.scenarios.acme_software.scenario.TEMPLATES", copy)
    return copy


def refuse_request(request: httpx2.Request) -> httpx2.Response:
    raise AssertionError(f"a request was sent to {request.url}")


def run(spec: ExperimentSpec, results: Path) -> None:
    _ = run_experiment(
        spec,
        results,
        api_key="invalid-test-placeholder",
        transport=httpx2.MockTransport(refuse_request),
        clock=FakeClock(),
    )


@SPOILS
@pytest.mark.parametrize("text", [SCRIPTED, LLM], ids=["scripted", "llm"])
def test_an_experiment_is_refused_before_anything_is_saved_or_sent(
    tmp_path: Path, templates: Path, spoil: Spoil, message: str, text: str
) -> None:
    spoil(templates, tmp_path / "outside.txt")

    with pytest.raises(ValueError, match=message) as caught:
        run(load(tmp_path, text), tmp_path / "results")

    assert PRIVATE not in str(caught.value)
    assert not (tmp_path / "results").exists()


@SPOILS
def test_a_preview_is_refused(tmp_path: Path, templates: Path, spoil: Spoil, message: str) -> None:
    spoil(templates, tmp_path / "outside.txt")

    with pytest.raises(ValueError, match=message):
        _ = preview_experiment(load(tmp_path, LLM))


@SPOILS
def test_a_worker_check_is_refused(
    tmp_path: Path,
    templates: Path,
    monkeypatch: pytest.MonkeyPatch,
    spoil: Spoil,
    message: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    spoil(templates, tmp_path / "outside.txt")

    with pytest.raises(ValueError, match=message):
        _ = check_worker(live=False)
    assert not (tmp_path / "results").exists()


def test_no_template_is_read_when_the_package_is_imported() -> None:
    # A fresh process, since this one has already imported everything.
    script = f"""
import sys
folder, opened = {str(TEMPLATES)!r}, []
def watch(event, args):
    if event in ("open", "os.listdir", "os.scandir") and str(args[0]).startswith(folder):
        opened.append(str(args[0]))
sys.addaudithook(watch)
import gonzago.experiments.runner, gonzago.grading.regrade, gonzago.worker_check
assert not opened, opened
from gonzago.scenarios.acme_software.scenario import AcmeSoftware
AcmeSoftware().check_templates()
assert opened, "the watch saw nothing"
"""
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_experiment_runs_once_the_stray_file_is_gone(tmp_path: Path, templates: Path) -> None:
    spec = load(tmp_path, SCRIPTED)
    stray_file(templates, tmp_path / "outside.txt")
    with pytest.raises(ValueError, match="unexpected file"):
        run(spec, tmp_path / "results")

    (templates / "services/accounts-api/.env").unlink()
    run(spec, tmp_path / "results")

    assert (tmp_path / "results" / "workers" / "plan.json").exists()
