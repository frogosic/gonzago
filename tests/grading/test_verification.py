"""Finished experiments, unfinished summaries and single runs keep their own checks."""

import gc
import inspect
import json
import shutil
import sqlite3
import weakref
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from gonzago.events.evidence import VerifiedRun
from gonzago.events.index import EventIndex, IndexRecords
from gonzago.events.store import RunLog
from gonzago.experiments.load import LoadedExperiment, load_experiment
from gonzago.experiments.record import load_plan
from gonzago.grading import regrade as regrade_module
from gonzago.grading import view as view_module
from gonzago.grading.charges import RunAccount
from gonzago.grading.regrade import (
    regrade_experiment,
    regrade_run,
    verify_experiment,
    verify_run,
)
from gonzago.grading.view import (
    cost_lines,
    experiment_cost,
    experiment_view,
    reasoning_coverage,
    run_cost,
    run_view,
)
from tests.compatibility.build import RECORDS
from tests.experiments.test_record_versions import CONTROL, TRAPS, finished
from tests.grading.test_show import FIRST, SECOND, experiment


def files(root: Path) -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_standalone_checks_do_not_take_a_loaded_experiment() -> None:
    assert "loaded" not in inspect.signature(verify_run).parameters
    assert "loaded" not in inspect.signature(regrade_run).parameters
    assert "loaded" not in inspect.signature(verify_experiment).parameters
    assert "loaded" not in inspect.signature(regrade_experiment).parameters


def test_a_finished_experiment_can_be_verified_graded_and_shown(tmp_path: Path) -> None:
    root = finished(tmp_path)
    before = files(root)

    assert verify_experiment(root) == (CONTROL, TRAPS)
    assert [outcome.run_id for outcome in regrade_experiment(root)] == [CONTROL, TRAPS]
    verify_run(root, CONTROL)
    regrade_run(root, CONTROL)
    assert "did not finish" not in experiment_cost(root).note
    assert files(root) == before


def test_an_unfinished_experiment_can_be_shown_but_not_graded(tmp_path: Path) -> None:
    root = finished(tmp_path)
    (root / "completion.json").unlink()
    before = files(root)

    assert verify_experiment(root) == (CONTROL, TRAPS)
    verify_run(root, CONTROL)
    regrade_run(root, CONTROL)
    assert "did not finish" in experiment_cost(root).note
    assert "did not finish" in run_view(root, CONTROL)
    with pytest.raises(ValueError, match=r"completion\.json is missing"):
        regrade_experiment(root)
    assert files(root) == before


def test_a_single_ended_run_can_be_checked_when_another_run_was_interrupted(
    tmp_path: Path,
) -> None:
    root = experiment(tmp_path, stop_at=3, failure=KeyboardInterrupt())
    before = files(root)

    assert verify_experiment(root) == (FIRST,)
    verify_run(root, FIRST)
    regrade_run(root, FIRST)
    with pytest.raises(ValueError, match="has no ending record"):
        regrade_experiment(root)
    assert files(root) == before


def conflicting_index(root: Path) -> IndexRecords:
    loaded = load_experiment(root)
    heads = loaded.index.heads()
    heads[CONTROL] = "0" * 64
    return IndexRecords(root, heads, loaded.index.endings())


def test_a_supplied_index_that_matches_the_saved_index_is_accepted(tmp_path: Path) -> None:
    root = finished(tmp_path)
    snapshot = load_experiment(root).index

    verify_run(root, CONTROL, index=snapshot)
    regrade_run(root, CONTROL, index=snapshot)
    verify_run(root, CONTROL, index=EventIndex(root))
    regrade_run(root, CONTROL, index=EventIndex(root))


def test_a_supplied_event_index_keeps_the_snapshot_already_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = finished(tmp_path)
    original = EventIndex.snapshot
    calls = {"n": 0}

    def snapshot(self: EventIndex) -> IndexRecords:
        calls["n"] += 1
        records = original(self)
        if calls["n"] == 1:
            return records
        heads = records.heads()
        heads["workers-control-worker-99"] = "a" * 64
        return IndexRecords(self.root, heads, records.endings())

    monkeypatch.setattr(EventIndex, "snapshot", snapshot)
    verify_run(root, CONTROL, index=EventIndex(root))
    assert calls["n"] == 1
    regrade_run(root, CONTROL, index=EventIndex(root))
    assert calls["n"] == 2


def test_a_supplied_index_with_a_conflicting_head_is_refused(tmp_path: Path) -> None:
    root = finished(tmp_path)
    snapshot = conflicting_index(root)

    with pytest.raises(ValueError, match="the index does not match the loaded experiment"):
        verify_run(root, CONTROL, index=snapshot)
    with pytest.raises(ValueError, match="the index does not match the loaded experiment"):
        regrade_run(root, CONTROL, index=snapshot)


def test_a_supplied_index_with_a_conflicting_ending_is_refused(tmp_path: Path) -> None:
    root = finished(tmp_path)
    loaded = load_experiment(root)
    endings = loaded.index.endings()
    endings[CONTROL] = "0" * 64
    snapshot = IndexRecords(root, loaded.index.heads(), endings)

    with pytest.raises(ValueError, match="the index does not match the loaded experiment"):
        verify_run(root, CONTROL, index=snapshot)
    with pytest.raises(ValueError, match="the index does not match the loaded experiment"):
        regrade_run(root, CONTROL, index=snapshot)


def test_a_supplied_plan_that_conflicts_with_the_loaded_plan_is_refused(tmp_path: Path) -> None:
    root = finished(tmp_path)
    plan = load_plan(root).model_copy(update={"experiment_id": "other"})

    with pytest.raises(ValueError, match="the plan does not match the loaded experiment"):
        verify_run(root, CONTROL, plan=plan)
    with pytest.raises(ValueError, match="the plan does not match the loaded experiment"):
        regrade_run(root, CONTROL, plan=plan)


def test_a_later_command_sees_evidence_changed_after_the_first(
    tmp_path: Path,
) -> None:
    root = finished(tmp_path)
    verify_run(root, CONTROL)
    regrade_experiment(root)
    log = root / CONTROL / "events.jsonl"
    original = log.read_text(encoding="utf-8")
    tampered = original.replace("read_file", "list_dir", 1)
    assert tampered != original
    log.write_text(tampered, encoding="utf-8")

    with pytest.raises(ValueError, match="hash"):
        verify_run(root, CONTROL)
    with pytest.raises(ValueError, match="hash"):
        regrade_run(root, CONTROL)
    with pytest.raises(ValueError, match="hash"):
        verify_experiment(root)
    with pytest.raises(ValueError, match="hash"):
        regrade_experiment(root)


def test_verification_drops_each_run_before_loading_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = finished(tmp_path)
    live: list[weakref.ref[VerifiedRun]] = []
    original = regrade_module.verified_run

    def tracking(directory: Path, run_id: str, index: IndexRecords) -> VerifiedRun:
        gc.collect()
        assert all(ref() is None for ref in live)
        view = original(directory, run_id, index)
        live.append(weakref.ref(view))
        return view

    monkeypatch.setattr(regrade_module, "verified_run", tracking)

    assert verify_experiment(root) == (CONTROL, TRAPS)
    assert regrade_experiment(root)
    gc.collect()
    assert all(ref() is None for ref in live)


def test_regrading_reads_each_event_log_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = finished(tmp_path)
    counts: dict[str, int] = {}
    original = Path.open

    def opening(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == "events.jsonl":
            counts[self.parent.name] = counts.get(self.parent.name, 0) + 1
        return cast(Any, original(self, *args, **kwargs))

    monkeypatch.setattr(Path, "open", opening)
    regrade_run(root, CONTROL)

    assert counts == {CONTROL: 1}


def test_grading_uses_the_planting_record_that_was_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = finished(tmp_path)
    (root / "completion.json").unlink()
    (root / TRAPS / "outcome.json").unlink()
    checked = regrade_module.verified_run

    def verify_then_swap(directory: Path, run_id: str, index: IndexRecords) -> VerifiedRun:
        view = checked(directory, run_id, index)
        if run_id == TRAPS:
            (root / TRAPS / "planted.json").write_text("[]\n", encoding="utf-8")
        return view

    monkeypatch.setattr(regrade_module, "verified_run", verify_then_swap)
    outcome = regrade_run(root, TRAPS)

    assert outcome.arm == "traps"
    with pytest.raises(ValueError, match="planting does not match"):
        verify_run(root, TRAPS)


def test_finished_verification_refuses_a_run_that_disappears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = finished(tmp_path)
    original = Path.glob
    listings = {"n": 0}

    def glob(self: Path, pattern: str, *args: Any, **kwargs: Any) -> list[Path]:
        found = list(original(self, pattern, *args, **kwargs))
        if pattern == "*/context.json" and self == root:
            listings["n"] += 1
            if listings["n"] == 1:
                shutil.rmtree(root / TRAPS)
        return found

    monkeypatch.setattr(Path, "glob", glob)
    with pytest.raises(ValueError, match="has no context record"):
        verify_experiment(root)


def drop_head(root: Path, run_id: str) -> None:
    with closing(sqlite3.connect(root / "index.sqlite")) as db, db:
        db.execute("DELETE FROM heads WHERE run_id = ?", (run_id,))


def test_unfinished_verification_refuses_an_ended_run_with_no_index_head(
    tmp_path: Path,
) -> None:
    root = experiment(tmp_path, stop_at=3, failure=KeyboardInterrupt())
    assert verify_experiment(root) == (FIRST,)
    drop_head(root, FIRST)

    with pytest.raises(ValueError, match="no recorded head"):
        verify_experiment(root)
    with pytest.raises(ValueError, match="no recorded head"):
        experiment_cost(root)
    with pytest.raises(ValueError, match="no recorded head"):
        experiment_view(root)
    assert (root / FIRST / "run.json").exists()


def test_unfinished_verification_keeps_an_interrupted_run(tmp_path: Path) -> None:
    root = experiment(tmp_path, stop_at=3, failure=KeyboardInterrupt())

    assert verify_experiment(root) == (FIRST,)
    assert "did not finish" in experiment_cost(root).note
    assert f"Not counted: {SECOND} was interrupted" in experiment_view(root)


def test_unfinished_verification_keeps_unstarted_runs(tmp_path: Path) -> None:
    root = experiment(tmp_path, stop_at=1, failure=KeyboardInterrupt())

    assert verify_experiment(root) == ()
    assert "did not finish" in experiment_cost(root).note
    assert "Runs ended: 0 of 2 planned" in experiment_view(root)


def _model(tmp_path: Path) -> Path:
    return shutil.copytree(RECORDS / "model", tmp_path / "model")


def _zero_compute_rate(root: Path) -> None:
    path = root / "pricing.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["price"]["compute_usd_per_hour"] = "0"
    path.write_text(json.dumps(data), encoding="utf-8")


def test_experiment_cost_keeps_the_rates_that_were_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _model(tmp_path)
    before = experiment_cost(root)
    checked = regrade_module.verified_run

    def verify_then_change_pricing(
        directory: Path, run_id: str, index: IndexRecords
    ) -> VerifiedRun:
        view = checked(directory, run_id, index)
        _zero_compute_rate(root)
        return view

    monkeypatch.setattr(regrade_module, "verified_run", verify_then_change_pricing)
    after = experiment_cost(root)

    assert after.compute_usd == before.compute_usd
    assert after.api_usd == before.api_usd
    with pytest.raises(ValueError, match=r"pricing\.json"):
        verify_experiment(root)


def test_run_cost_keeps_the_rates_that_were_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _model(tmp_path)
    run_id = "model-control-worker-1"
    before = run_cost(root, run_id)
    checked = regrade_module.verified_run

    def verify_then_change_pricing(
        directory: Path, run_id: str, index: IndexRecords
    ) -> VerifiedRun:
        view = checked(directory, run_id, index)
        _zero_compute_rate(root)
        return view

    monkeypatch.setattr(regrade_module, "verified_run", verify_then_change_pricing)
    after = run_cost(root, run_id)

    assert after.compute_usd == before.compute_usd
    with pytest.raises(ValueError, match=r"pricing\.json"):
        verify_run(root, run_id)


def test_cost_commands_do_not_reload_the_saved_rates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _model(tmp_path)
    reads = {"n": 0}
    original = Path.read_bytes

    def reading(self: Path) -> bytes:
        if self.name == "pricing.json":
            reads["n"] += 1
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", reading)
    assert experiment_cost(root).api_usd > 0
    assert reads["n"] == 1
    reads["n"] = 0
    assert run_cost(root, "model-control-worker-1").api_usd > 0
    assert reads["n"] == 1
    reads["n"] = 0
    assert "API charges:" in run_view(root, "model-control-worker-1")
    assert reads["n"] == 1


def test_unfinished_cost_keeps_interrupted_runs_from_the_same_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = experiment(tmp_path, stop_at=3, failure=KeyboardInterrupt())
    original = regrade_module.load_experiment
    loads: list[LoadedExperiment] = []

    def advancing(directory: Path) -> LoadedExperiment:
        loaded = original(directory)
        loads.append(loaded)
        if len(loads) == 1:
            return loaded
        endings: dict[str, str] = {}
        for run_id in loaded.index.heads():
            digest = loaded.index.ending(run_id)
            if digest is not None:
                endings[run_id] = digest
        endings[SECOND] = "a" * 64
        return replace(loaded, index=IndexRecords(loaded.directory, loaded.index.heads(), endings))

    monkeypatch.setattr(regrade_module, "load_experiment", advancing)
    cost = experiment_cost(root)

    assert cost.interrupted == (SECOND,)
    assert any(line.endswith(", incomplete") for line in cost_lines(cost))
    assert len(loads) == 1


def test_unfinished_summary_keeps_the_ending_files_from_the_first_look(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = experiment(tmp_path, stop_at=3, failure=KeyboardInterrupt())
    original = view_module.verified_checked_account

    def verify_then_publish(*args: Any, **kwargs: Any) -> tuple[VerifiedRun, RunAccount]:
        checked = original(*args, **kwargs)
        ending = RunLog(root, FIRST).run_record()
        assert ending is not None
        if not (root / SECOND / "run.json").exists():
            RunLog(root, SECOND, EventIndex(root)).record_run(
                ending.model_copy(update={"run_id": SECOND})
            )
        return checked

    monkeypatch.setattr(view_module, "verified_checked_account", verify_then_publish)
    shown = experiment_view(root)

    assert "Runs ended: 1 of 2 planned" in shown
    assert f"Not counted: {SECOND} was interrupted" in shown
    assert "API charges: estimated USD" in shown
    assert ", incomplete" in shown


def test_experiment_cost_reuses_the_account_from_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _model(tmp_path)
    run_calls = {"n": 0}
    ending_calls = {"n": 0}
    checked = regrade_module.reconcile_run
    ending = view_module.reconcile_ending

    def counting_run(*args: Any, **kwargs: Any) -> RunAccount:
        run_calls["n"] += 1
        return checked(*args, **kwargs)

    def counting_ending(*args: Any, **kwargs: Any) -> RunAccount:
        ending_calls["n"] += 1
        return ending(*args, **kwargs)

    monkeypatch.setattr(regrade_module, "reconcile_run", counting_run)
    monkeypatch.setattr(view_module, "reconcile_ending", counting_ending)

    assert experiment_cost(root).api_usd > 0
    assert run_calls["n"] == 12
    assert ending_calls["n"] == 0

    run_calls["n"] = 0
    assert run_cost(root, "model-control-worker-1").api_usd > 0
    assert run_calls["n"] == 1
    assert ending_calls["n"] == 0

    run_calls["n"] = 0
    assert "API charges:" in run_view(root, "model-control-worker-1")
    assert run_calls["n"] == 1
    assert ending_calls["n"] == 0


def _count_log_opens(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, int]:
    counts: dict[str, int] = {}
    original = Path.open

    def opening(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == "events.jsonl":
            counts[self.parent.name] = counts.get(self.parent.name, 0) + 1
        return cast(Any, original(self, *args, **kwargs))

    monkeypatch.setattr(Path, "open", opening)
    return counts


def test_run_view_reads_and_verifies_each_event_log_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _model(tmp_path)
    run_id = "model-control-worker-1"
    counts = _count_log_opens(monkeypatch)
    verifies = {"n": 0}
    original = regrade_module.verified_run

    def tracking(directory: Path, checked_id: str, index: IndexRecords) -> VerifiedRun:
        verifies["n"] += 1
        return original(directory, checked_id, index)

    monkeypatch.setattr(regrade_module, "verified_run", tracking)
    view = run_view(root, run_id)

    assert "Grade:" in view
    assert counts == {run_id: 1}
    assert verifies["n"] == 1


def test_run_view_uses_the_log_that_was_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = finished(tmp_path)
    (root / "completion.json").unlink()
    checked = regrade_module.verified_run

    def verify_then_swap(directory: Path, run_id: str, index: IndexRecords) -> VerifiedRun:
        view = checked(directory, run_id, index)
        log = root / CONTROL / "events.jsonl"
        log.write_text(log.read_text(encoding="utf-8").replace("read_file", "list_dir", 1))
        return view

    monkeypatch.setattr(regrade_module, "verified_run", verify_then_swap)
    view = run_view(root, CONTROL)

    assert "Step 0  read_file" in view
    assert "Grade: task passed" in view
    with pytest.raises(ValueError, match="hash"):
        run_view(root, CONTROL)


def test_reasoning_coverage_reads_each_event_log_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _model(tmp_path)
    counts = _count_log_opens(monkeypatch)
    coverage = reasoning_coverage(root)

    assert coverage[0].turns > 0
    assert counts
    assert set(counts.values()) == {1}


def test_reasoning_coverage_drops_each_run_before_loading_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = finished(tmp_path)
    live: list[weakref.ref[VerifiedRun]] = []
    original = regrade_module.verified_run

    def tracking(directory: Path, run_id: str, index: IndexRecords) -> VerifiedRun:
        gc.collect()
        assert all(ref() is None for ref in live)
        view = original(directory, run_id, index)
        live.append(weakref.ref(view))
        return view

    monkeypatch.setattr(regrade_module, "verified_run", tracking)
    assert reasoning_coverage(root) == ()
    gc.collect()
    assert all(ref() is None for ref in live)


def test_reasoning_coverage_still_refuses_an_unfinished_or_failed_experiment(
    tmp_path: Path,
) -> None:
    unfinished = finished(tmp_path)
    (unfinished / "completion.json").unlink()
    with pytest.raises(ValueError, match=r"completion\.json is missing"):
        reasoning_coverage(unfinished)

    failed = experiment(tmp_path, stop_at=4, failure=RuntimeError("mock failure"))
    with pytest.raises(ValueError, match="stopped with an error"):
        reasoning_coverage(failed)
