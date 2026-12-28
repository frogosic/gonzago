"""A saved experiment must hold every run it started, made by the kind of agent it names."""

import json
import shutil
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from gonzago.experiments.runner import run_experiment
from gonzago.experiments.spec import ExperimentSpec
from gonzago.grading.regrade import regrade_experiment, verify_experiment
from gonzago.grading.view import experiment_cost, experiment_view
from gonzago.reports.render import write_report
from gonzago.sandbox.clock import FakeClock
from tests.grading.test_regrade import SCRIPTED, run_scripted, run_without_entries
from tests.grading.test_show import experiment
from tests.grading.test_unknown_usage import time_out_after_one_turn

CHECKS = (verify_experiment, regrade_experiment, experiment_cost, write_report)
UNFINISHED_CHECKS = (verify_experiment, experiment_cost, experiment_view)


@pytest.fixture(autouse=True)
def isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_CUSTOM_HEADERS", raising=False)


def change(path: Path, edit: Callable[[Any], object]) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    edit(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def two_pairs(tmp_path: Path) -> Path:
    text = SCRIPTED.replace("seeds: [1]", "seeds: [1, 2]")
    cell, arms, rest = text.partition("arms:")
    for one, both in (("8", "16"), ("6", "12"), ("1100000", "2200000"), ('"0.55"', '"1.10"')):
        cell = cell.replace(f": {one}\n", f": {both}\n")
    path = tmp_path / "experiment.yaml"
    path.write_text(cell + arms + rest, encoding="utf-8")
    run_experiment(ExperimentSpec.load(path), tmp_path / "results", clock=FakeClock())
    return tmp_path / "results" / "workers"


def remove_runs(root: Path, *run_ids: str) -> None:
    """Remove runs from the folder and the plan, leaving the index as it was."""
    for run_id in run_ids:
        shutil.rmtree(root / run_id)
    change(
        root / "plan.json",
        lambda plan: plan.update(
            runs=[run for run in plan["runs"] if run["run_id"] not in run_ids]
        ),
    )


def relabel(root: Path, agent: str) -> None:
    """Name another agent kind in the plan and in every record that depends on it."""
    calls_a_model = agent == "llm"
    price = json.loads((root / "pricing.json").read_text(encoding="utf-8"))["price"]
    ceiling = price["input_ceiling"] if calls_a_model else None
    limits: dict[str, int] = {}

    def edit(plan: Any) -> None:
        plan.update(agent=agent, input_ceiling=ceiling, bundled_input_ceiling=ceiling)
        limits.update({run["run_id"]: run["budget"]["max_output_tokens"] for run in plan["runs"]})

    change(root / "plan.json", edit)
    for run_id, limit in limits.items():
        output = limit if calls_a_model else None
        change(
            root / run_id / "context.json",
            lambda context, output=output: context.update(max_output_tokens=output),
        )


def add_ending(root: Path, run_id: str) -> None:
    with closing(sqlite3.connect(root / "index.sqlite")) as db:
        db.execute("INSERT INTO endings VALUES (?, ?)", (run_id, "a" * 64))
        db.commit()


@pytest.mark.parametrize("seed", [1, 2])
def test_a_pair_removed_from_the_folder_and_the_plan_is_refused(tmp_path: Path, seed: int) -> None:
    root = two_pairs(tmp_path)
    assert len(regrade_experiment(root)) == 4
    removed = (f"workers-control-worker-{seed}", f"workers-traps-worker-{seed}")
    remove_runs(root, *removed)

    for check in CHECKS:
        with pytest.raises(ValueError, match="index lists runs that are not in the plan") as error:
            check(root)
        assert str(error.value).endswith(": " + ", ".join(removed))
    assert not (root / "report.md").exists()


def test_an_unplanned_ending_without_a_head_is_refused(tmp_path: Path) -> None:
    root = run_scripted(tmp_path)
    extra = "workers-control-worker-99"
    add_ending(root, extra)

    for check in CHECKS:
        with pytest.raises(ValueError, match="index lists runs that are not in the plan") as error:
            check(root)
        assert str(error.value).endswith(": " + extra)
    assert not (root / "report.md").exists()


def test_an_unfinished_experiment_refuses_an_unplanned_ending_without_a_head(
    tmp_path: Path,
) -> None:
    root = experiment(tmp_path, stop_at=3, failure=KeyboardInterrupt())
    extra = "deadline-control-worker-99"
    add_ending(root, extra)

    for check in UNFINISHED_CHECKS:
        with pytest.raises(ValueError, match="index lists runs that are not in the plan") as error:
            check(root)
        assert str(error.value).endswith(": " + extra)


def test_an_unfinished_experiment_keeps_a_started_run_without_an_ending(
    tmp_path: Path,
) -> None:
    root = experiment(tmp_path, stop_at=3, failure=KeyboardInterrupt())

    assert verify_experiment(root) == ("deadline-control-worker-1",)
    assert "deadline-traps-worker-1" in experiment_view(root)


def test_scripted_runs_cannot_be_relabelled_as_model_runs(tmp_path: Path) -> None:
    root = run_scripted(tmp_path)
    verify_experiment(root)
    relabel(root, "llm")

    for check in CHECKS:
        with pytest.raises(ValueError, match="was not made by the planned agent, llm"):
            check(root)


def test_model_runs_cannot_be_relabelled_as_scripted_runs(tmp_path: Path) -> None:
    root = time_out_after_one_turn(tmp_path, "anthropic", runs=0)
    verify_experiment(root)
    relabel(root, "scripted")

    for check in CHECKS:
        with pytest.raises(ValueError, match="was not made by the planned agent, scripted"):
            check(root)


def test_a_model_run_without_a_reply_cannot_be_relabelled(tmp_path: Path) -> None:
    root, _ = run_without_entries(tmp_path)
    verify_experiment(root)
    relabel(root, "scripted")

    with pytest.raises(ValueError, match="was not made by the planned agent, scripted"):
        verify_experiment(root)
