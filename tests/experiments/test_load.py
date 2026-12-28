"""One operation reads the plan, prices, roster, index and completion once."""

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from gonzago.events.store import digest
from gonzago.experiments.load import load_experiment
from gonzago.experiments.record import load_plan, load_rates
from gonzago.grading.compare import compare_experiment
from gonzago.grading.regrade import regrade_experiment, verify_experiment
from gonzago.grading.view import experiment_view
from gonzago.reports.build import build_report
from tests.experiments.test_record_versions import finished

ROOT_RECORDS = ("plan.json", "pricing.json", "completion.json")


@pytest.fixture(autouse=True)
def isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_CUSTOM_HEADERS", raising=False)


def count_reads(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    counts = {name: 0 for name in ROOT_RECORDS}
    original = Path.read_bytes

    def reading(self: Path) -> bytes:
        if self.name in counts and self.parent.name == "workers":
            counts[self.name] += 1
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", reading)
    return counts


def test_loading_parses_the_same_bytes_it_hashes(tmp_path: Path) -> None:
    root = finished(tmp_path)
    loaded = load_experiment(root)

    assert loaded.plan == load_plan(root)
    assert loaded.rates == load_rates(root)
    assert loaded.plan_digest == digest((root / "plan.json").read_bytes())
    assert loaded.pricing_digest == digest((root / "pricing.json").read_bytes())
    assert loaded.roster == loaded.plan.runs
    assert loaded.finished
    assert loaded.index.path == root / "index.sqlite"


def test_regrading_reads_the_experiment_records_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = finished(tmp_path)
    counts = count_reads(monkeypatch)

    regrade_experiment(root)

    assert counts == {"plan.json": 1, "pricing.json": 1, "completion.json": 1}


def test_verifying_reads_the_experiment_records_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = finished(tmp_path)
    counts = count_reads(monkeypatch)

    verify_experiment(root)

    assert counts == {"plan.json": 1, "pricing.json": 1, "completion.json": 1}


def test_showing_reads_the_experiment_records_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = finished(tmp_path)
    counts = count_reads(monkeypatch)

    experiment_view(root)

    assert counts == {"plan.json": 1, "pricing.json": 1, "completion.json": 1}


def test_comparing_reads_the_experiment_records_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = finished(tmp_path)
    counts = count_reads(monkeypatch)

    compare_experiment(root)

    assert counts == {"plan.json": 1, "pricing.json": 1, "completion.json": 1}


def test_reporting_reads_the_experiment_records_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = finished(tmp_path)
    counts = count_reads(monkeypatch)

    build_report(root)

    assert counts == {"plan.json": 1, "pricing.json": 1, "completion.json": 1}


def test_a_changed_plan_is_refused_from_the_loaded_bytes(tmp_path: Path) -> None:
    root = finished(tmp_path)
    path = root / "plan.json"
    path.write_bytes(path.read_bytes().replace(b'"tool_calls":9,', b'"tool_calls":8,', 1))

    with pytest.raises(ValueError, match="changed since the experiment finished"):
        regrade_experiment(root)


def test_a_missing_index_is_refused_when_loading(tmp_path: Path) -> None:
    root = finished(tmp_path)
    (root / "index.sqlite").unlink()

    with pytest.raises(ValueError, match="the experiment index is missing"):
        load_experiment(root)


def test_verifying_opens_the_index_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = finished(tmp_path)
    count = {"n": 0}
    original = sqlite3.connect

    def connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        count["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect)
    verify_experiment(root)

    assert count["n"] == 1


def test_regrading_opens_the_index_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = finished(tmp_path)
    count = {"n": 0}
    original = sqlite3.connect

    def connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        count["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect)
    regrade_experiment(root)

    assert count["n"] == 1
