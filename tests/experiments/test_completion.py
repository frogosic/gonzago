"""A finished experiment is bound by its completion record, and an unfinished one is not scored."""

import hashlib
import json
import shutil
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from gonzago.events.evidence import verified_run
from gonzago.events.index import EventIndex
from gonzago.experiments.completion import require_sealed, save_completion
from gonzago.experiments.load import load_experiment
from gonzago.experiments.record import load_plan
from gonzago.grading.regrade import regrade_experiment, regrade_run, verify_experiment
from gonzago.grading.view import UNFINISHED_NOTE, experiment_cost, run_view
from gonzago.reports.render import write_report
from tests.experiments.test_record_versions import (
    CONTROL,
    TRAPS,
    asked_model,
    change,
    finished,
    read,
)
from tests.saved import drop_ending_hashes

COMPLETION = "completion.json"
CHECKS = (verify_experiment, regrade_experiment, experiment_cost, write_report)
SCORING = (regrade_experiment, write_report)
CHANGED = "changed since the experiment finished"


@pytest.fixture(autouse=True)
def isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_CUSTOM_HEADERS", raising=False)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def query(root: Path, statement: str, *values: str) -> list[Any]:
    with closing(sqlite3.connect(root / "index.sqlite")) as db, db:
        return db.execute(statement, values).fetchall()


def refused_everywhere(root: Path, message: str) -> None:
    for check in CHECKS:
        with pytest.raises(ValueError, match=message):
            check(root)
    assert not (root / "report.md").exists()


def test_the_record_holds_the_hash_of_every_other_record(tmp_path: Path) -> None:
    root = finished(tmp_path)
    heads = dict(query(root, "SELECT run_id, head FROM heads"))

    assert read(root / COMPLETION) == {
        "schema_version": 4,
        "instance_id": read(root / "plan.json")["instance_id"],
        "plan": sha256(root / "plan.json"),
        "pricing": sha256(root / "pricing.json"),
        "runs": [
            {
                "run_id": run_id,
                "context": sha256(root / run_id / "context.json"),
                "planted": sha256(root / run_id / "planted.json"),
                "ending": sha256(root / run_id / "run.json"),
                "outcome": sha256(root / run_id / "outcome.json"),
                "log_head": heads[run_id],
            }
            for run_id in (CONTROL, TRAPS)
        ],
    }
    for check in CHECKS:
        check(root)
    assert UNFINISHED_NOTE not in run_view(root, CONTROL)


def larger_cell_budget(plan: Any) -> None:
    plan["cell_budget"]["tool_calls"] += 1


def larger_run_budget(plan: Any) -> None:
    for run in plan["runs"]:
        run["budget"]["wall_time_ms"] += 1


def other_settings(plan: Any) -> None:
    plan["request_settings"] = {"service_tier": "flex"}


@pytest.mark.parametrize("edit", [larger_cell_budget, larger_run_budget, other_settings])
def test_a_value_held_only_in_the_plan_cannot_change(
    tmp_path: Path, edit: Callable[[Any], None]
) -> None:
    root = finished(tmp_path)
    change(root / "plan.json", edit)

    refused_everywhere(root, rf"{CHANGED}: plan\.json$")
    with pytest.raises(ValueError, match=CHANGED):
        run_view(root, CONTROL)


def test_the_same_edit_in_every_record_that_holds_a_value_is_refused(tmp_path: Path) -> None:
    root = finished(tmp_path)
    for path in (root / "plan.json", *root.glob("*/context.json")):
        change(path, lambda record: record.update(harness_version="9.9.9"))

    refused_everywhere(root, rf"{CHANGED}: plan\.json, {CONTROL}/context\.json$")


@pytest.mark.parametrize(
    "name",
    [
        "plan.json",
        "pricing.json",
        *(f"{TRAPS}/{name}.json" for name in ("context", "planted", "run", "outcome")),
    ],
)
def test_every_bound_file_must_keep_its_exact_content(tmp_path: Path, name: str) -> None:
    root = finished(tmp_path)
    path = root / name
    path.write_bytes(path.read_bytes() + b"\n")
    if name.endswith("run.json"):  # the index holds this hash too
        query(root, "UPDATE endings SET digest = ? WHERE run_id = ?", sha256(path), TRAPS)

    refused_everywhere(root, f"{CHANGED}: {name}$")


def test_a_log_and_its_index_head_cannot_change_together(tmp_path: Path) -> None:
    root = finished(tmp_path)
    change(root / COMPLETION, lambda record: record["runs"][0].update(log_head="0" * 64))

    refused_everywhere(root, f"{CHANGED}: {CONTROL}/events.jsonl$")


def test_completion_is_checked_against_the_loaded_run_bytes(tmp_path: Path) -> None:
    root = finished(tmp_path)
    loaded = load_experiment(root)
    assert loaded.completion is not None
    view = verified_run(root, CONTROL, loaded.index)
    sealed = require_sealed(
        root,
        loaded.completion,
        loaded.plan,
        CONTROL,
        plan_digest=loaded.plan_digest,
        pricing_digest=loaded.pricing_digest,
        context_digest=view.context_digest,
        planted_digest=view.planted_digest,
        ending_digest=view.ending_digest,
        outcome_digest=view.outcome_digest,
        log_head=view.head,
    )
    assert sealed.run_id == CONTROL

    with pytest.raises(ValueError, match=rf"{CHANGED}: {CONTROL}/context\.json$"):
        require_sealed(
            root,
            loaded.completion,
            loaded.plan,
            CONTROL,
            plan_digest=loaded.plan_digest,
            pricing_digest=loaded.pricing_digest,
            context_digest="0" * 64,
            planted_digest=view.planted_digest,
            ending_digest=view.ending_digest,
            outcome_digest=view.outcome_digest,
            log_head=view.head,
        )


def leave_out_a_run(record: Any) -> None:
    del record["runs"][1]


def swap_the_runs(record: Any) -> None:
    record["runs"].reverse()


def name_another_instance(record: Any) -> None:
    record["instance_id"] = "0" * 32


@pytest.mark.parametrize("edit", [leave_out_a_run, swap_the_runs, name_another_instance])
def test_a_record_for_another_roster_is_refused(
    tmp_path: Path, edit: Callable[[Any], None]
) -> None:
    root = finished(tmp_path)
    change(root / COMPLETION, edit)

    refused_everywhere(root, "completion record does not match the plan")


def test_a_completion_schema_that_differs_from_the_plan_is_refused(tmp_path: Path) -> None:
    root = finished(tmp_path)
    change(root / COMPLETION, lambda record: record.update(schema_version=2))

    refused_everywhere(root, "completion record does not match the plan")


@pytest.mark.parametrize("text", ["", "{}", "[]"])
def test_a_damaged_record_is_refused(tmp_path: Path, text: str) -> None:
    root = finished(tmp_path)
    (root / COMPLETION).write_text(text, encoding="utf-8")

    refused_everywhere(root, "invalid completion record")


def drop_heads(root: Path) -> None:
    query(root, "DROP TABLE heads")


def drop_index(root: Path) -> None:
    (root / "index.sqlite").unlink()


@pytest.mark.parametrize(
    ("remove", "message"),
    [
        (drop_index, "the experiment index is missing"),
        (drop_heads, "no recorded head"),
        (drop_ending_hashes, "no recorded hash of its ending"),
    ],
)
def test_a_missing_part_of_the_index_is_refused(
    tmp_path: Path, remove: Callable[[Path], None], message: str
) -> None:
    root = finished(tmp_path)
    remove(root)

    refused_everywhere(root, message)


def test_a_missing_outcome_is_rebuilt_only_as_it_was(tmp_path: Path) -> None:
    root = finished(tmp_path)
    before = regrade_experiment(root)
    (root / CONTROL / "outcome.json").unlink()
    assert regrade_experiment(root) == before
    assert regrade_run(root, CONTROL) == before[0]

    change(root / COMPLETION, lambda record: record["runs"][0].update(outcome="0" * 64))
    for check in SCORING:
        with pytest.raises(ValueError, match="outcome differs from the completion record"):
            check(root)


def test_an_experiment_without_the_record_is_shown_but_not_scored(tmp_path: Path) -> None:
    root = finished(tmp_path)
    (root / COMPLETION).unlink()

    for check in SCORING:
        with pytest.raises(ValueError, match=r"completion\.json is missing"):
            check(root)
    assert not (root / "report.md").exists()
    assert UNFINISHED_NOTE in run_view(root, CONTROL)
    assert experiment_cost(root).note.endswith(UNFINISHED_NOTE)


def test_a_stopped_experiment_still_shows_what_it_cost(tmp_path: Path) -> None:
    asked_model(tmp_path, "anthropic")  # the first of two runs fails, so the second never starts
    root = tmp_path / "results" / "workers"
    assert not (root / COMPLETION).exists()
    assert not (root / TRAPS).exists()

    cost = experiment_cost(root)
    assert (cost.calls, cost.calls_without_usage) == (1, 1)
    assert cost.reserved_usd > 0
    assert cost.note.endswith(UNFINISHED_NOTE)
    assert UNFINISHED_NOTE in run_view(root, CONTROL)
    for check in SCORING:
        with pytest.raises(ValueError, match="planned runs are missing"):
            check(root)

    shutil.rmtree(root / CONTROL)
    with pytest.raises(ValueError, match="planned runs are missing"):
        experiment_cost(root)


def test_the_record_is_written_once(tmp_path: Path) -> None:
    root = finished(tmp_path)
    before = json.dumps(read(root / COMPLETION))
    with pytest.raises(ValueError, match="already records its completion"):
        save_completion(root, load_plan(root), EventIndex(root))
    assert json.dumps(read(root / COMPLETION)) == before
