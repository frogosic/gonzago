"""A matching unpublished ending is named, and is never treated as a finished run."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from gonzago.cli import app
from gonzago.events.evidence import verified_run
from gonzago.events.index import EventIndex
from gonzago.events.store import LogError
from tests.grading.test_report import run_scripted
from tests.grading.test_show import FIRST, SECOND, experiment, refused, show

MATCHING = f"run {FIRST} has no published ending; run.json.partial matches the recorded hash"
MISSING = f"run {FIRST} has no ending record"
CONTROL = "workers-control-worker-1"


def _files(root: Path) -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def _command_refused(name: str, root: Path) -> str:
    before = _files(root)
    result = CliRunner().invoke(app, [name, str(root)])
    assert _files(root) == before
    assert result.exit_code == 1
    return result.stderr


def _unpublish(run_dir: Path) -> Path:
    ending = run_dir / "run.json"
    partial = run_dir / "run.json.partial"
    partial.write_bytes(ending.read_bytes())
    ending.unlink()
    return partial


def test_a_matching_partial_is_named_and_not_taken_as_the_ending(tmp_path: Path) -> None:
    root = experiment(tmp_path, stop_at=3, failure=KeyboardInterrupt())
    partial = _unpublish(root / FIRST)
    before = _files(root)

    for target in ((), (FIRST,)):
        message = refused(root, *target)
        assert MATCHING in message
        assert MISSING not in message
        assert "interrupted before it ended" not in message
    assert _files(root) == before
    assert not (root / FIRST / "run.json").exists()
    assert partial.is_file()


def test_grade_and_report_still_refuse_a_matching_partial(tmp_path: Path) -> None:
    root = run_scripted(tmp_path)
    partial = _unpublish(root / CONTROL)
    matching = f"run {CONTROL} has no published ending; run.json.partial matches the recorded hash"

    assert matching in refused(root)
    assert matching in _command_refused("grade", root)
    assert matching in _command_refused("report", root)
    assert not (root / CONTROL / "run.json").exists()
    assert partial.is_file()
    assert not (root / "report.md").exists()


def test_an_absent_partial_keeps_the_missing_ending_diagnostic(tmp_path: Path) -> None:
    root = experiment(tmp_path, stop_at=3, failure=KeyboardInterrupt())
    (root / FIRST / "run.json").unlink()

    for target in ((), (FIRST,)):
        message = refused(root, *target)
        assert MISSING in message
        assert "run.json.partial" not in message


def test_a_mismatched_partial_keeps_the_missing_ending_diagnostic(tmp_path: Path) -> None:
    root = experiment(tmp_path, stop_at=3, failure=KeyboardInterrupt())
    ending = root / FIRST / "run.json"
    (root / FIRST / "run.json.partial").write_bytes(ending.read_bytes() + b"\n")
    ending.unlink()

    for target in ((), (FIRST,)):
        message = refused(root, *target)
        assert MISSING in message
        assert "matches the recorded hash" not in message
    assert not (root / FIRST / "run.json").exists()


def test_an_unindexed_partial_is_still_an_ordinary_interruption(tmp_path: Path) -> None:
    root = experiment(tmp_path, stop_at=3, failure=KeyboardInterrupt())
    assert EventIndex(root).ending(SECOND) is None
    (root / SECOND / "run.json.partial").write_bytes(b'{"run_id":"partial"}\n')
    shown = show(root)

    assert f"Not counted: {SECOND} was interrupted before it ended" in shown
    assert "run.json.partial" not in shown
    assert f"run {SECOND} was interrupted before it ended" in refused(root, SECOND)
    assert not (root / SECOND / "run.json").exists()
    with pytest.raises(LogError, match=f"run {SECOND} has no ending record"):
        verified_run(root, SECOND, EventIndex(root))


def test_a_removed_final_ending_is_not_taken_for_a_matching_partial(tmp_path: Path) -> None:
    root = run_scripted(tmp_path)
    (root / CONTROL / "run.json").unlink()

    message = refused(root)
    assert f"run {CONTROL} has no ending record" in message
    assert "run.json.partial" not in message
    assert f"run {CONTROL} has no ending record" in _command_refused("grade", root)
    assert f"run {CONTROL} has no ending record" in _command_refused("report", root)


def test_a_leftover_partial_is_ignored_when_the_ending_is_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = run_scripted(tmp_path)
    ending = root / CONTROL / "run.json"
    partial = root / CONTROL / "run.json.partial"
    partial.write_bytes(ending.read_bytes())
    reads: list[Path] = []
    original = Path.read_bytes

    def reading(self: Path) -> bytes:
        reads.append(self)
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", reading)
    view = verified_run(root, CONTROL, EventIndex(root))

    assert view.ending.run_id == CONTROL
    assert ending in reads
    assert partial not in reads
    monkeypatch.undo()
    shown = show(root)
    assert "Runs ended:" in shown
    assert partial.is_file()
    assert ending.is_file()


def test_an_unreadable_published_ending_keeps_the_missing_ending_diagnostic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = run_scripted(tmp_path)
    ending = root / CONTROL / "run.json"
    partial = root / CONTROL / "run.json.partial"
    partial.write_bytes(ending.read_bytes())
    original = Path.read_bytes

    def reading(self: Path) -> bytes:
        if self == ending:
            raise PermissionError(self)
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", reading)
    with pytest.raises(LogError, match=f"run {CONTROL} has no ending record"):
        verified_run(root, CONTROL, EventIndex(root))
    result = CliRunner().invoke(app, ["show", str(root)])

    assert result.exit_code == 1
    assert f"run {CONTROL} has no ending record" in result.stderr
    assert "matches the recorded hash" not in result.stderr
    assert ending.is_file()
    assert partial.is_file()
