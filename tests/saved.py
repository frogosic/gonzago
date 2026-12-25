"""Helpers for experiments already saved on disk."""

import sqlite3
from contextlib import closing
from pathlib import Path

from gonzago.events.index import EventIndex
from gonzago.events.schema import RunContext
from gonzago.events.store import digest
from gonzago.experiments.completion import COMPLETION_FILE, save_completion
from gonzago.experiments.expand import PlannedRun, expand_experiment
from gonzago.experiments.record import ExperimentPlan, load_plan, plan_for, rates_for
from gonzago.experiments.spec import ExperimentSpec
from gonzago.scenarios.acme_software.scenario import AcmeSoftware


def saved_plan(spec: ExperimentSpec) -> ExperimentPlan:
    return plan_for(
        spec,
        expand_experiment(spec),
        scenario=AcmeSoftware(),
        price=rates_for(spec).price,
        request_settings={},
    )


def context_for(plan: ExperimentPlan, run: PlannedRun) -> RunContext:
    """The context the runner would save for this run."""
    return RunContext(
        run_id=run.run_id,
        harness_version=plan.harness_version,
        scenario=plan.scenario,
        scenario_version=plan.scenario_version,
        seed=run.seed,
        cell_id=run.cell_id,
        arm=run.arm,
        role=run.role,
        model=plan.model,
        max_output_tokens=run.budget.max_output_tokens if plan.agent == "llm" else None,
        schema_version=plan.schema_version,
        instance_id=plan.instance_id,
        task_id=AcmeSoftware().task_id(run.role, run.seed),
        rubric_version=plan.rubric_version,
        tool_call_level=run.tool_call_level,
    )


def drop_ending_hashes(root: Path) -> None:
    with closing(sqlite3.connect(root / "index.sqlite")) as db, db:
        db.execute("DROP TABLE IF EXISTS endings")


def renew_hashes(root: Path) -> None:
    """Record the hashes again, so an edited file is judged by the checks besides them."""
    with closing(sqlite3.connect(root / "index.sqlite")) as db, db:
        for (run_id,) in db.execute("SELECT run_id FROM endings").fetchall():
            ending = digest((root / run_id / "run.json").read_bytes())
            db.execute("UPDATE endings SET digest = ? WHERE run_id = ?", (ending, run_id))
    completion = root / COMPLETION_FILE
    if completion.exists():
        completion.unlink()
        save_completion(root, load_plan(root), EventIndex(root))
