"""A report that stops halfway leaves a complete older set, or one that is visibly mixed."""

import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from gonzago.reports import render
from gonzago.reports.build import ExperimentReport, build_report
from gonzago.reports.render import write_report
from tests.grading.test_report import run_scripted

FILES = ("report.md", "report.json", "runs.json")


def shown_id(name: str, content: bytes) -> str:
    """The report ID as a reader finds it. A file that was cut off has none or cannot be read."""
    text = content.decode()
    if name == "report.md":
        [found] = re.findall(r"^Report ID ([0-9a-f]{64})$", text, flags=re.MULTILINE)
        return found
    return json.loads(text)["report_id"]


def published(root: Path) -> dict[str, bytes]:
    return {name: (root / name).read_bytes() for name in FILES if (root / name).exists()}


def older_report(directory: Path) -> ExperimentReport:
    return replace(build_report(directory), smallest_label="an older result")


def stop_at(monkeypatch: pytest.MonkeyPatch, method: str, number: int) -> None:
    """Interrupt this write or replacement of a report file. A write stops halfway."""
    original = getattr(Path, method)
    seen: list[Path] = []

    def interrupted(self: Path, argument: bytes | Path) -> object:
        if self.name.removesuffix(".partial") in FILES:
            seen.append(self)
            if len(seen) == number:
                if isinstance(argument, bytes):
                    original(self, argument[: len(argument) // 2])
                raise KeyboardInterrupt
        return original(self, argument)

    monkeypatch.setattr(Path, method, interrupted)


@pytest.mark.parametrize("older", [False, True])
@pytest.mark.parametrize("number", [1, 2, 3])
@pytest.mark.parametrize("method", ["write_bytes", "replace"])
def test_an_interrupted_report_is_never_mistaken_for_a_complete_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str, number: int, older: bool
) -> None:
    root = run_scripted(tmp_path)
    if older:
        with monkeypatch.context() as patch:
            patch.setattr(render, "build_report", older_report)
            write_report(root)
    before = published(root)

    with monkeypatch.context() as patch:
        stop_at(patch, method, number)
        with pytest.raises(KeyboardInterrupt):
            write_report(root)
    left = published(root)

    # Every file that is there can be read to its end.
    ids = {shown_id(name, content) for name, content in left.items()}
    replaced = number - 1 if method == "replace" else 0
    if replaced == 0:
        assert left == before
    else:
        assert len(ids) == 2 if older else len(left) == replaced

    write_report(root)
    after = published(root)
    assert set(after) == set(FILES)
    assert len({shown_id(name, content) for name, content in after.items()}) == 1
    assert all(after[name] != before[name] for name in before)
    assert not list(root.glob("*.partial"))
