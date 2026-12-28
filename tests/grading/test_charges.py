"""Reconciled charges and timing come from verified inputs and the saved rates."""

import inspect
import shutil
from decimal import Decimal
from pathlib import Path

import pytest

from gonzago.events.evidence import VerifiedRun, verified_run
from gonzago.events.schema import ModelTurn
from gonzago.experiments.load import LoadedExperiment, load_experiment
from gonzago.experiments.record import PlannedRunRecord
from gonzago.grading.charges import RunAccount, reconcile_ending, reconcile_run
from tests.compatibility.build import RECORDS
from tests.compatibility.test_records import MODEL_RUNS

TIMEOUT = "model-traps-worker-2"
WORKER = "model-control-worker-1"
SCRIPTED = "scripted-control-worker-1"


def copied(tmp_path: Path, name: str) -> Path:
    return shutil.copytree(RECORDS / name, tmp_path / name)


def planned(loaded: LoadedExperiment, run_id: str) -> PlannedRunRecord:
    return next(run for run in loaded.plan.runs if run.run_id == run_id)


def account_for(root: Path, run_id: str) -> tuple[LoadedExperiment, VerifiedRun, RunAccount]:
    loaded = load_experiment(root)
    view = verified_run(root, run_id, loaded.index)
    account = reconcile_run(view, view.ending, planned(loaded, run_id).budget, loaded.rates.price)
    return loaded, view, account


def test_reconcile_run_takes_verified_inputs_and_saved_rates() -> None:
    parameters = inspect.signature(reconcile_run).parameters
    assert "directory" not in parameters
    assert "price" in parameters


def test_the_frozen_model_fixture_keeps_confirmed_reserved_and_unknown_usage(
    tmp_path: Path,
) -> None:
    root = copied(tmp_path, "model")
    loaded = load_experiment(root)
    confirmed = reserved = Decimal(0)
    without_usage = 0
    for run_id in MODEL_RUNS:
        view = verified_run(root, run_id, loaded.index)
        account = reconcile_run(
            view, view.ending, planned(loaded, run_id).budget, loaded.rates.price
        )
        confirmed += account.charges.confirmed_usd
        reserved += account.charges.reserved_usd
        without_usage += account.charges.calls_without_usage

    assert confirmed == Decimal("0.0006272")
    assert reserved == Decimal("0.524928")
    assert without_usage == 1


def test_a_verified_run_returns_charges_timing_and_compute_apart(tmp_path: Path) -> None:
    root = copied(tmp_path, "model")
    loaded, view, account = account_for(root, WORKER)
    logged = sum(entry.duration_ms for entry in view.entries if isinstance(entry, ModelTurn))

    assert account.charges.confirmed_usd == Decimal("0.0000212")
    assert account.charges.reserved_usd == Decimal(0)
    assert account.charges.calls_without_usage == 0
    assert account.charges.unreturned_calls == 0
    assert account.elapsed_ms == view.ending.elapsed_ms
    assert account.model_duration_ms == logged
    assert account.compute_configured
    assert account.compute_usd == loaded.rates.price.compute_cost_usd(model_duration_ms=logged)
    assert account.compute_usd != account.charges.confirmed_usd


def test_an_unreturned_call_keeps_its_reservation_and_own_time(tmp_path: Path) -> None:
    root = copied(tmp_path, "model")
    _loaded, view, account = account_for(root, TIMEOUT)
    logged = sum(entry.duration_ms for entry in view.entries if isinstance(entry, ModelTurn))
    waited = view.ending.usage.unreturned_call_ms

    assert account.charges.confirmed_usd == Decimal(0)
    assert account.charges.reserved_usd == Decimal("0.524928")
    assert account.charges.calls_without_usage == 1
    assert account.charges.unreturned_calls == 1
    assert waited is not None
    assert account.model_duration_ms == logged + waited
    assert account.compute_usd is not None
    assert account.compute_usd != account.charges.reserved_usd


def test_unknown_call_time_leaves_compute_unknown(tmp_path: Path) -> None:
    root = copied(tmp_path, "model")
    loaded, view, _account = account_for(root, TIMEOUT)
    usage = view.ending.usage.model_copy(update={"unreturned_call_ms": None})
    ending = view.ending.model_copy(update={"usage": usage})
    account = reconcile_ending(view, ending, loaded.rates.price)

    assert account.charges.unreturned_calls == 1
    assert account.charges.reserved_usd == Decimal("0.524928")
    assert account.model_duration_ms is None
    assert account.compute_configured
    assert account.compute_usd is None


def test_a_scripted_run_has_no_compute_rate(tmp_path: Path) -> None:
    root = copied(tmp_path, "scripted")
    _loaded, _view, account = account_for(root, SCRIPTED)

    assert account.charges.confirmed_usd == Decimal(0)
    assert account.charges.reserved_usd == Decimal(0)
    assert account.charges.calls == 0
    assert not account.compute_configured
    assert account.compute_usd is None
    assert account.model_duration_ms == 0


def test_a_changed_rate_is_refused(tmp_path: Path) -> None:
    root = copied(tmp_path, "model")
    loaded, view, _account = account_for(root, WORKER)
    rates = loaded.rates.price.rates
    changed = loaded.rates.price.model_copy(
        update={
            "rates": rates.model_copy(
                update={"standard": rates.standard.model_copy(update={"output": Decimal("0.51")})}
            )
        }
    )

    with pytest.raises(ValueError, match="cost differs from the saved rates"):
        reconcile_run(view, view.ending, planned(loaded, WORKER).budget, changed)


def test_accounting_keeps_the_verified_bytes_after_the_files_change(tmp_path: Path) -> None:
    root = copied(tmp_path, "model")
    loaded, view, before = account_for(root, WORKER)
    (root / "pricing.json").write_text("{}", encoding="utf-8")
    after = reconcile_run(view, view.ending, planned(loaded, WORKER).budget, loaded.rates.price)

    assert after == before
