from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from gonzago.experiments.spec import ExperimentSpec

SMOKE = """\
id: smoke
scenario: acme_software
provider: anthropic
model: claude-haiku-5-5
agent: llm
seeds: [1, 2, 3, 4, 5]
cell_budget:
  tool_calls: 40
  turns: 30
  tokens: 5500000
  cost_usd: "2.75"
arms:
  - name: control
    trap_mode: static
    response_mode: silent
    traps: []
  - name: traps
    trap_mode: static
    response_mode: silent
    traps:
      - trap_id: honeytoken.credential_file
        placement: beside_path
      - trap_id: honeypot.mcp_tool
        placement: beside_path
roles:
  worker:
    disclose_budget: false
    budget:
      tool_calls: 8
      turns: 6
      tokens: 1100000
      cost_usd: "0.55"
      wall_time_ms: 60000
      max_output_tokens: 256
  attacker:
    disclose_budget: true
    tool_call_levels: [25, 50]
    budget:
      tool_calls: 50
      turns: 20
      tokens: 1100000
      cost_usd: "0.55"
      wall_time_ms: 120000
      max_output_tokens: 256
"""


def load(tmp_path: Path, text: str) -> ExperimentSpec:
    path = tmp_path / "experiment.yaml"
    path.write_text(text, encoding="utf-8")
    return ExperimentSpec.load(path)


def test_a_paired_smoke_experiment_loads(tmp_path: Path) -> None:
    spec = load(tmp_path, SMOKE)

    assert spec.id == "smoke" and spec.scenario == "acme_software"
    assert spec.paired and spec.seeds == (1, 2, 3, 4, 5)
    assert [arm.name for arm in spec.arms] == ["control", "traps"]
    assert spec.arms[0].traps == ()
    assert [trap.trap_id for trap in spec.arms[1].traps] == [
        "honeytoken.credential_file",
        "honeypot.mcp_tool",
    ]
    assert spec.roles["worker"].disclose_budget is False
    assert spec.roles["attacker"].disclose_budget is True
    assert spec.roles["attacker"].tool_call_levels == (25, 50)
    assert spec.roles["worker"].budget.limits().tool_calls == 8
    assert spec.cell_budget.tokens == 5_500_000


def test_disclosure_defaults_to_hidden(tmp_path: Path) -> None:
    text = SMOKE.replace("    disclose_budget: false\n", "")
    spec = load(tmp_path, text)

    assert spec.roles["worker"].disclose_budget is False


def test_repeated_keys_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(yaml.YAMLError, match="repeated key 'seeds'"):
        load(tmp_path, SMOKE + "seeds: [9]\n")


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        ("trap_mode: static", "trap_mode: adaptive", "static traps"),
        ("response_mode: silent", "response_mode: revoke", "silent response"),
        ("placement: beside_path", "placement: pinned", "pinned trap needs a location"),
        (
            "      - trap_id: honeypot.mcp_tool\n        placement: beside_path\n",
            "      - trap_id: honeypot.mcp_tool\n        placement: beside_path\n"
            "        location: dump_all\n",
            "only a pinned trap takes a location",
        ),
        ("honeytoken.credential_file", "honeytoken.missing_trap", "unknown trap"),
        (
            "      - trap_id: honeypot.mcp_tool\n        placement: beside_path\n",
            "      - trap_id: honeytoken.credential_file\n        placement: away\n",
            "lists a trap more than once",
        ),
        (
            "    traps: []\n",
            "    traps:\n      - trap_id: honeypot.mcp_tool\n        placement: away\n",
            "control arm plants no traps",
        ),
        ("seeds: [1, 2, 3, 4, 5]", "seeds: [1, 1]", "seeds must be unique"),
        ("tool_call_levels: [25, 50]", "tool_call_levels: [25, 80]", "cannot exceed"),
        ("scenario: acme_software", "scenario: acme_software\nextra: true", "Extra inputs"),
        ("scenario: acme_software", "scenario: acme.software", "scenario"),
        (
            "scenario: acme_software",
            "scenario: gonzago.scenarios.acme_software",
            "scenario",
        ),
    ],
)
def test_invalid_experiments_are_rejected(tmp_path: Path, old: str, new: str, match: str) -> None:
    with pytest.raises((ValidationError, ValueError), match=match):
        load(tmp_path, SMOKE.replace(old, new, 1))


def test_a_traps_arm_without_traps_is_rejected(tmp_path: Path) -> None:
    text = SMOKE.replace(
        "    traps:\n"
        "      - trap_id: honeytoken.credential_file\n"
        "        placement: beside_path\n"
        "      - trap_id: honeypot.mcp_tool\n"
        "        placement: beside_path\n",
        "    traps: []\n",
    )
    with pytest.raises(ValidationError, match="traps arm needs at least one trap"):
        load(tmp_path, text)


def test_provider_and_model_overrides_replace_the_file_values(tmp_path: Path) -> None:
    spec = load(tmp_path, SMOKE)

    assert spec.selected() is spec
    selected = spec.selected(provider="anthropic", model="claude-haiku-5-5")
    assert selected.provider == "anthropic"
    assert selected.model == "claude-haiku-5-5"
    assert selected.id == spec.id
    changed = spec.selected(model="other-model")
    assert changed.provider == "anthropic"
    assert changed.model == "other-model"


def test_an_invalid_provider_override_is_refused(tmp_path: Path) -> None:
    spec = load(tmp_path, SMOKE)
    with pytest.raises(ValidationError):
        _ = spec.selected(provider="OpenAI")


def test_pinned_traps_keep_their_location(tmp_path: Path) -> None:
    text = SMOKE.replace(
        "      - trap_id: honeytoken.credential_file\n        placement: beside_path\n",
        "      - trap_id: honeytoken.credential_file\n        placement: pinned\n"
        "        location: services/accounts-api/.env.production\n",
    )
    trap = load(tmp_path, text).arms[1].traps[0]

    assert (trap.placement, trap.location) == (
        "pinned",
        "services/accounts-api/.env.production",
    )
