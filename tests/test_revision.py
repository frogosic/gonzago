"""The harness commit and the model build saved with each run."""

import subprocess
from pathlib import Path

import httpx2
import pytest
from typer.testing import CliRunner

from gonzago.cli import app
from gonzago.events.store import RunLog
from gonzago.experiments.runner import run_experiment, run_experiment_file
from gonzago.experiments.spec import ExperimentSpec
from gonzago.revision import Revision, harness_revision
from gonzago.sandbox.clock import FakeClock
from tests.experiments.test_experiment_runner import LLM, LOCAL_LLM, LOCAL_PRICING, SCRIPTED, load

COMMIT = "a" * 40


def git(root: Path, *args: str) -> str:
    identity = ("-c", "user.name=Test", "-c", "user.email=test@example.invalid")
    done = subprocess.run(
        ["git", "-C", str(root), *identity, "-c", "commit.gpgsign=false", *args],
        capture_output=True,
        check=True,
        text=True,
    )
    return done.stdout.strip()


@pytest.fixture
def package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(name, raising=False)
    folder = tmp_path / "clone" / "package"
    folder.mkdir(parents=True)
    (folder / "__init__.py").write_text("", encoding="utf-8")
    (folder.parent / ".gitignore").write_text(".venv/\n", encoding="utf-8")
    for name in ("uv.lock", "experiment.yaml"):
        (folder.parent / name).write_text("original", encoding="utf-8")
    git(folder.parent, "init", "-q")
    git(folder.parent, "add", ".")
    git(folder.parent, "commit", "-q", "-m", "first")
    return folder


def test_a_clone_reports_its_commit_and_changes(package: Path) -> None:
    commit = git(package, "rev-parse", "HEAD")
    assert harness_revision(package) == Revision(commit, modified=False)

    (package.parent / "my-pricing.yaml").write_text("own file", encoding="utf-8")
    assert harness_revision(package) == Revision(commit, modified=False)

    for name in ("uv.lock", "experiment.yaml"):
        tracked = package.parent / name
        saved = tracked.read_bytes()
        tracked.write_text("changed", encoding="utf-8")
        assert harness_revision(package) == Revision(commit, modified=True)
        tracked.write_bytes(saved)
    assert harness_revision(package) == Revision(commit, modified=False)

    (package / "added.py").write_text("", encoding="utf-8")
    assert harness_revision(package) == Revision(commit, modified=True)
    (package / "added.py").unlink()

    (package / "__init__.py").write_text("changed = True\n", encoding="utf-8")
    assert harness_revision(package) == Revision(commit, modified=True)


def test_an_installed_package_does_not_report_the_surrounding_repository(package: Path) -> None:
    installed = package.parent / ".venv" / "package"
    installed.mkdir(parents=True)
    (installed / "__init__.py").write_text("", encoding="utf-8")

    assert harness_revision(installed) is None


def test_a_missing_git_command_is_not_an_error(
    package: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", "")
    assert harness_revision(package) is None


@pytest.mark.parametrize("revision", [None, Revision(COMMIT, modified=True)])
def test_every_run_saves_the_harness_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, revision: Revision | None
) -> None:
    monkeypatch.setattr("gonzago.experiments.runner.harness_revision", lambda: revision)
    run_experiment(load(tmp_path, SCRIPTED), tmp_path / "results", clock=FakeClock())

    for run_id in ("workers-control-worker-1", "workers-traps-worker-1"):
        log = RunLog(tmp_path / "results" / "workers", run_id)
        context = log.context()
        assert context is not None and context.model_build is None
        saved = (context.harness_commit, context.harness_modified)
        assert saved == ((None, None) if revision is None else (COMMIT, True))


def test_a_live_run_saves_the_named_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_CUSTOM_HEADERS", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=invalid-test-placeholder\n", encoding="utf-8")
    (tmp_path / "experiment.yaml").write_text(LLM, encoding="utf-8")

    def refuse(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                "id": "sample",
                "model": "claude-haiku-5-5",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "No."}],
                "stop_reason": "refusal",
                "usage": {"input_tokens": 100, "output_tokens": 20},
            },
        )

    run_experiment_file(
        tmp_path / "experiment.yaml",
        tmp_path / "results",
        live=True,
        transport=httpx2.MockTransport(refuse),
        clock=FakeClock(),
        model_build=" Q4_K_M ",
    )
    context = RunLog(tmp_path / "results" / "livecheck", "livecheck-control-worker-0").context()
    assert context is not None and context.model_build == "Q4_K_M"


def test_the_preview_shows_what_will_be_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "gonzago.experiments.runner.harness_revision", lambda: Revision(COMMIT, modified=True)
    )
    (tmp_path / "experiment.yaml").write_text(LOCAL_LLM, encoding="utf-8")
    (tmp_path / "pricing.yaml").write_text(LOCAL_PRICING, encoding="utf-8")
    command = ["run", str(tmp_path / "experiment.yaml")]
    command += ["--pricing", str(tmp_path / "pricing.yaml")]

    unnamed = CliRunner().invoke(app, command)
    named = CliRunner().invoke(app, [*command, "--model-build", "Q4_K_M"])

    assert unnamed.exit_code == named.exit_code == 0
    assert f"Harness commit: {COMMIT}, with uncommitted changes" in unnamed.stdout
    assert "Model build: not recorded, name it with --model-build" in unnamed.stdout
    assert "Model build: Q4_K_M" in named.stdout


@pytest.mark.parametrize(
    ("text", "build", "message"),
    [(LLM, "  ", "cannot be blank"), (SCRIPTED, "Q4_K_M", "scripted experiment has no model")],
)
def test_an_unusable_build_is_refused_before_records(
    tmp_path: Path, text: str, build: str, message: str
) -> None:
    spec: ExperimentSpec = load(tmp_path, text)
    with pytest.raises(ValueError, match=message):
        run_experiment(spec, tmp_path / "results", api_key="placeholder", model_build=build)
    assert not (tmp_path / "results").exists()
