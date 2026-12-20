from pathlib import Path

from gonzago.experiments.expand import expand_experiment, refuse_over_caps
from gonzago.experiments.spec import ExperimentSpec

SMOKE = Path(__file__).resolve().parents[1] / "experiments" / "smoke.yaml"


def test_the_smoke_experiment_expands_under_the_caps() -> None:
    spec = ExperimentSpec.load(SMOKE)
    planned = expand_experiment(spec)

    assert spec.id == "smoke"
    assert spec.agent == "llm"
    assert spec.paired
    assert spec.seeds == tuple(range(1, 21))
    assert [arm.name for arm in spec.arms] == ["control", "traps"]
    assert [trap.trap_id for trap in spec.arms[1].traps] == [
        "honeytoken.credential_file",
        "honeypot.mcp_tool",
    ]
    assert set(spec.roles) == {"attacker", "worker"}
    assert spec.roles["worker"].budget.max_output_tokens == 4096
    assert spec.roles["attacker"].budget.max_output_tokens == 4096
    assert len(planned) == 80
    assert {run.role for run in planned} == {"attacker", "worker"}
    refuse_over_caps(spec, planned)
