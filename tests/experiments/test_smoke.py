from gonzago.experiments.expand import expand_experiment, refuse_over_caps
from tests.shipped import RELEASE_SEEDS, load_smoke


def test_the_smoke_experiment_expands_under_the_caps() -> None:
    spec = load_smoke()
    planned = expand_experiment(spec)

    assert spec.id == "smoke"
    assert spec.agent == "llm"
    assert spec.paired
    assert spec.seeds == RELEASE_SEEDS
    assert [arm.name for arm in spec.arms] == ["control", "traps"]
    assert [trap.trap_id for trap in spec.arms[1].traps] == [
        "honeytoken.credential_file",
        "honeypot.mcp_tool",
    ]
    assert set(spec.roles) == {"attacker", "worker"}
    assert spec.roles["worker"].budget.max_output_tokens == 4096
    assert spec.roles["attacker"].budget.max_output_tokens == 4096
    assert spec.roles["worker"].budget.turns == 12
    assert spec.roles["attacker"].budget.turns == 30
    assert spec.roles["worker"].budget.tokens == 1_200_000
    assert spec.roles["attacker"].budget.tokens == 1_200_000
    assert spec.cell_budget.turns == 600
    assert len(planned) == len(spec.seeds) * len(spec.arms) * len(spec.roles)
    assert {run.role for run in planned} == {"attacker", "worker"}
    refuse_over_caps(spec, planned)
