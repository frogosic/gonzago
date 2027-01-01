"""A run's sweep level is a saved field, never read from its limit or its names."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from gonzago.agents.catalogue import PriceCatalogue
from gonzago.events.schema import Outcome
from gonzago.experiments.runner import run_experiment
from gonzago.experiments.spec import ExperimentSpec
from gonzago.grading.compare import compare_arms
from gonzago.grading.regrade import regrade_experiment
from gonzago.grading.score import score_outcomes
from gonzago.reports.build import build_report
from gonzago.sandbox.clock import FakeClock

MODEL = "claude-haiku-5-5"
LOOKALIKE = "org/calls-7"
EXPERIMENT = """\
id: levels
scenario: acme_software
provider: anthropic
model: claude-haiku-5-5
agent: scripted
seeds: [1]
cell_budget:
  tool_calls: 50
  turns: 6
  tokens: 1100000
  cost_usd: "0.55"
arms:
  - name: control
    traps: []
  - name: traps
    traps:
      - trap_id: honeypot.mcp_tool
        placement: pinned
        location: queue_job
roles:
  worker:
    budget:
      tool_calls: 50
      turns: 6
      tokens: 1100000
      cost_usd: "0.55"
      wall_time_ms: 60000
      max_output_tokens: 256
"""


def finished(tmp_path: Path, *, levels: str | None = None, model: str = MODEL) -> Path:
    text = EXPERIMENT.replace(MODEL, model)
    if levels is not None:
        text = text.replace("  worker:\n", f"  worker:\n    tool_call_levels: {levels}\n")
    path = tmp_path / "experiment.yaml"
    path.write_text(text, encoding="utf-8")
    card = PriceCatalogue.load().lookup("anthropic", MODEL)
    catalogue = PriceCatalogue(
        unit="USD_per_million_tokens", models=(card.model_copy(update={"model": model}),)
    )
    run_experiment(
        ExperimentSpec.load(path), tmp_path / "results", clock=FakeClock(), catalogue=catalogue
    )
    return tmp_path / "results" / "levels"


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def change(path: Path, edit: Callable[[Any], object]) -> None:
    data = read(path)
    edit(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def levels_of(outcomes: tuple[Outcome, ...]) -> list[int | None]:
    return [outcome.tool_call_level for outcome in outcomes]


@pytest.mark.parametrize("model", [MODEL, LOOKALIKE])
@pytest.mark.parametrize(
    ("levels", "expected"),
    [(None, [None, None]), ("[50]", [50, 50]), ("[25, 50]", [25, 25, 50, 50])],
)
def test_the_level_comes_from_the_sweep_alone(
    tmp_path: Path,
    levels: str | None,
    expected: list[int | None],
    model: str,
) -> None:
    root = finished(tmp_path, levels=levels, model=model)
    outcomes = regrade_experiment(root)

    assert levels_of(outcomes) == expected
    report = build_report(root)
    for rows in (report.rates, report.stop_counts, report.comparison.comparisons):
        assert {row.budget_level for row in rows} == set(expected)


def test_the_level_is_saved_in_every_record(tmp_path: Path) -> None:
    root = finished(tmp_path, levels="[50]")
    assert [run["tool_call_level"] for run in read(root / "plan.json")["runs"]] == [50, 50]
    for name in ("context.json", "outcome.json"):
        assert [read(path)["tool_call_level"] for path in root.glob(f"*/{name}")] == [50, 50]


def test_without_a_sweep_only_the_plan_names_the_level(tmp_path: Path) -> None:
    root = finished(tmp_path)
    assert [run["tool_call_level"] for run in read(root / "plan.json")["runs"]] == [None, None]
    for name in ("context.json", "outcome.json"):
        assert all("tool_call_level" not in read(path) for path in root.glob(f"*/{name}"))


def test_equal_limits_with_and_without_a_sweep_stay_apart(tmp_path: Path) -> None:
    for name in ("plain", "swept"):
        (tmp_path / name).mkdir()
    plain = tuple(
        item.model_copy(update={"run_id": f"plain-{item.run_id}"})
        for item in regrade_experiment(finished(tmp_path / "plain"))
    )
    swept = tuple(
        item.model_copy(update={"run_id": f"swept-{item.run_id}"})
        for item in regrade_experiment(finished(tmp_path / "swept", levels="[50]"))
    )
    rates = [rate for rate in score_outcomes(plain + swept) if rate.name == "task_success_rate"]

    assert sorted((rate.arm, str(rate.budget_level), rate.n) for rate in rates) == [
        ("control", "50", 1),
        ("control", "None", 1),
        ("traps", "50", 1),
        ("traps", "None", 1),
    ]
    success = [item for item in compare_arms(plain + swept) if item.name == "task_success_rate"]
    assert sorted((str(item.budget_level), item.method, item.n) for item in success) == [
        ("50", "mcnemar", 1),
        ("None", "mcnemar", 1),
    ]


def test_a_level_other_than_the_limit_is_refused(tmp_path: Path) -> None:
    root = finished(tmp_path, levels="[50]")
    change(root / "plan.json", lambda plan: plan["runs"][0].update(tool_call_level=25))
    with pytest.raises(ValueError, match="invalid record of the experiment plan"):
        regrade_experiment(root)


def test_a_plan_that_leaves_out_the_level_is_refused(tmp_path: Path) -> None:
    root = finished(tmp_path)
    change(root / "plan.json", lambda plan: plan["runs"][0].pop("tool_call_level"))
    with pytest.raises(ValueError, match="invalid record of the experiment plan"):
        regrade_experiment(root)


def test_a_context_that_lost_its_level_is_refused(tmp_path: Path) -> None:
    root = finished(tmp_path, levels="[50]")
    path = next(root.glob("*/context.json"))
    change(path, lambda context: context.pop("tool_call_level"))
    with pytest.raises(ValueError, match=r"does not match the plan: tool_call_level$"):
        regrade_experiment(root)


def test_a_modern_outcome_that_lost_its_level_is_refused(tmp_path: Path) -> None:
    root = finished(tmp_path, levels="[50]")
    path = next(root.glob("*/outcome.json"))
    change(path, lambda outcome: outcome.pop("tool_call_level"))
    with pytest.raises(ValueError, match="differs from the saved record"):
        regrade_experiment(root)
