from pathlib import Path

import pytest

from gonzago.experiments.expand import expand_experiment, refuse_over_caps
from gonzago.experiments.spec import ExperimentSpec

WORKER = """\
id: smoke
scenario: acme_software
provider: anthropic
model: claude-haiku-5-5
agent: scripted
seeds: [1, 2]
cell_budget:
  tool_calls: 16
  turns: 12
  tokens: 2200000
  cost_usd: "1.10"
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
      tool_calls: 8
      turns: 6
      tokens: 1100000
      cost_usd: "0.55"
      wall_time_ms: 60000
      max_output_tokens: 256
"""


def load(tmp_path: Path, text: str) -> ExperimentSpec:
    path = tmp_path / "experiment.yaml"
    path.write_text(text, encoding="utf-8")
    return ExperimentSpec.load(path)


def test_a_paired_experiment_expands_shared_seeds_and_budgets(tmp_path: Path) -> None:
    runs = expand_experiment(load(tmp_path, WORKER))

    assert [run.run_id for run in runs] == [
        "smoke-control-worker-1",
        "smoke-traps-worker-1",
        "smoke-traps-worker-2",
        "smoke-control-worker-2",
    ]
    twins = [run for run in runs if run.seed == 1]
    assert twins[0].role == twins[1].role == "worker"
    assert twins[0].budget == twins[1].budget
    assert twins[0].traps == ()
    assert twins[1].traps[0].location == "queue_job"
    refuse_over_caps(load(tmp_path, WORKER), runs)


@pytest.mark.parametrize("levels", ["", "    tool_call_levels: [4, 6, 8]\n"])
@pytest.mark.parametrize("seeds", [[7], [3, 9], [5, 1, 8], [4, 2, 9, 6]])
def test_twins_run_back_to_back_and_take_turns_going_first(
    tmp_path: Path, seeds: list[int], levels: str
) -> None:
    text = WORKER.replace("seeds: [1, 2]", f"seeds: {seeds}")
    spec = load(tmp_path, text.replace("  worker:\n", f"  worker:\n{levels}"))
    runs = expand_experiment(spec)
    pairs = list(zip(runs[::2], runs[1::2], strict=True))

    # Each pair is one seed at one level, in the order the file lists them.
    order = [(level, seed) for level in ([4, 6, 8] if levels else [None]) for seed in seeds]
    assert [(first.tool_call_level, first.seed) for first, _ in pairs] == order
    assert [(second.tool_call_level, second.seed) for _, second in pairs] == order
    assert all({first.arm, second.arm} == {"control", "traps"} for first, second in pairs)
    assert all(bool(run.traps) == (run.arm == "traps") for run in runs)

    starts = [first.arm for first, _ in pairs]
    assert starts == [("control", "traps")[number % 2] for number in range(len(pairs))]
    assert expand_experiment(spec) == runs


def test_tool_call_levels_become_separate_cells(tmp_path: Path) -> None:
    text = WORKER.replace(
        "  worker:\n    budget:\n",
        "  worker:\n    tool_call_levels: [4, 8]\n    budget:\n",
    )
    spec = load(tmp_path, text)
    runs = expand_experiment(spec)

    assert {run.cell_id for run in runs} == {
        "acme_software/control/worker/claude-haiku-5-5/calls-4",
        "acme_software/control/worker/claude-haiku-5-5/calls-8",
        "acme_software/traps/worker/claude-haiku-5-5/calls-4",
        "acme_software/traps/worker/claude-haiku-5-5/calls-8",
    }
    assert {(run.tool_call_level, run.budget.tool_calls) for run in runs} == {(4, 4), (8, 8)}
    refuse_over_caps(spec, runs)


def test_a_limit_without_a_sweep_is_not_a_level(tmp_path: Path) -> None:
    """The same 8-call limit, once as the plain budget and once as a sweep of one level."""
    plain = expand_experiment(load(tmp_path, WORKER))
    swept = expand_experiment(
        load(tmp_path, WORKER.replace("  worker:\n", "  worker:\n    tool_call_levels: [8]\n"))
    )

    assert {(run.tool_call_level, run.budget.tool_calls) for run in plain} == {(None, 8)}
    assert {(run.tool_call_level, run.budget.tool_calls) for run in swept} == {(8, 8)}


def test_a_cell_that_exceeds_its_budget_is_refused(tmp_path: Path) -> None:
    spec = load(tmp_path, WORKER.replace("tool_calls: 16", "tool_calls: 15"))
    runs = expand_experiment(spec)

    with pytest.raises(ValueError, match=r"cell .* exceeds the cell tool_calls budget"):
        refuse_over_caps(spec, runs)


def test_a_run_that_exceeds_a_hard_cap_is_refused(tmp_path: Path) -> None:
    spec = load(
        tmp_path,
        WORKER.replace("tool_calls: 8", "tool_calls: 51").replace(
            "tool_calls: 16", "tool_calls: 102"
        ),
    )
    runs = expand_experiment(spec)

    with pytest.raises(ValueError, match="hard tool_calls cap"):
        refuse_over_caps(spec, runs)


def test_a_run_that_exceeds_the_output_token_cap_is_refused(tmp_path: Path) -> None:
    spec = load(tmp_path, WORKER.replace("max_output_tokens: 256", "max_output_tokens: 4097"))
    runs = expand_experiment(spec)

    with pytest.raises(ValueError, match="hard max_output_tokens cap"):
        refuse_over_caps(spec, runs)


def test_a_run_may_use_the_wall_time_cap_but_not_exceed_it(tmp_path: Path) -> None:
    at_cap = load(tmp_path, WORKER.replace("wall_time_ms: 60000", "wall_time_ms: 600000"))
    refuse_over_caps(at_cap, expand_experiment(at_cap))

    over = load(tmp_path, WORKER.replace("wall_time_ms: 60000", "wall_time_ms: 600001"))
    with pytest.raises(ValueError, match="hard wall_time_ms cap"):
        refuse_over_caps(over, expand_experiment(over))
