import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from gonzago.cli import app
from gonzago.experiments.expand import expand_experiment, refuse_over_caps
from gonzago.experiments.shipped import PACKAGED_SMOKE, resolve_experiment
from gonzago.experiments.spec import ExperimentSpec
from tests.shipped import EXAMPLES, SMOKE, load_smoke


def test_the_packaged_smoke_experiment_matches_the_repository_file() -> None:
    assert PACKAGED_SMOKE.read_bytes() == SMOKE.read_bytes()


def test_resolve_experiment_accepts_a_path_or_the_packaged_name(tmp_path: Path) -> None:
    custom = tmp_path / "custom.yaml"
    custom.write_text("id: custom\n", encoding="utf-8")

    assert resolve_experiment(str(SMOKE)) == SMOKE
    assert resolve_experiment(str(custom)) == custom
    assert resolve_experiment("smoke") == PACKAGED_SMOKE


def test_resolve_experiment_refuses_a_missing_name_or_a_directory(tmp_path: Path) -> None:
    missing = str(tmp_path / "missing.yaml")
    with pytest.raises(ValueError, match=re.escape(f"experiment not found: {missing}")):
        resolve_experiment(missing)
    with pytest.raises(ValueError, match="is not an experiment file"):
        resolve_experiment(str(tmp_path))


def test_a_local_file_named_smoke_takes_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local = tmp_path / "smoke"
    local.write_text("id: local\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    assert resolve_experiment("smoke") == Path("smoke")


def test_packaged_smoke_previews_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["run", "smoke"])

    assert result.exit_code == 0
    planned = expand_experiment(load_smoke())
    preview = f"Offline preflight: smoke, anthropic/claude-haiku-5-5, {len(planned)} runs."
    assert preview in result.stdout
    assert "Standard rates USD per million tokens: input 0.10, output 0.50" in result.stdout
    assert "Only --live contacts the selected provider." in result.stdout
    assert not (tmp_path / "results").exists()


def test_smoke_can_preview_qwen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(
        app,
        ["run", "smoke", "--provider", "local", "--model", "Qwen4-35B-A3B"],
    )

    assert result.exit_code == 0
    planned = expand_experiment(load_smoke())
    preview = f"Offline preflight: smoke, local/Qwen4-35B-A3B, {len(planned)} runs."
    assert preview in result.stdout
    assert "Standard rates USD per million tokens: input 0, output 0, cache read 0" in result.stdout
    assert not (tmp_path / "results").exists()


def test_smoke_can_preview_a_local_card(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text(
        """\
unit: USD_per_million_tokens
models:
  - provider: local
    model: local-offline
    source: self-hosted
    checked: 2026-12-22
    input_ceiling: 200000
    max_output: 8192
    rates:
      standard:
        uncached_input: 0
        output: 0
        cache_read: 0
""",
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        app,
        [
            "run",
            "smoke",
            "--provider",
            "local",
            "--model",
            "local-offline",
            "--pricing",
            str(pricing),
        ],
    )

    assert result.exit_code == 0
    planned = expand_experiment(load_smoke())
    preview = f"Offline preflight: smoke, local/local-offline, {len(planned)} runs."
    assert preview in result.stdout
    assert "Standard rates USD per million tokens: input 0, output 0, cache read 0" in result.stdout
    assert not (tmp_path / "results").exists()


def test_example_experiments_keep_the_smoke_seeds_and_caps() -> None:
    smoke = load_smoke()
    planned = expand_experiment(smoke)

    for path, experiment_id, provider, model in EXAMPLES:
        spec = ExperimentSpec.load(path)
        assert spec.id == experiment_id
        assert spec.provider == provider
        assert spec.model == model
        assert spec.scenario == smoke.scenario
        assert spec.agent == smoke.agent
        assert spec.seeds == smoke.seeds
        assert spec.cell_budget == smoke.cell_budget
        assert spec.arms == smoke.arms
        if provider == "local":
            # Local inference is slower, so only its wall time differs from smoke.
            assert {role.budget.wall_time_ms for role in spec.roles.values()} == {600_000}
            roles = {
                name: role.model_copy(
                    update={
                        "budget": role.budget.model_copy(
                            update={"wall_time_ms": smoke.roles[name].budget.wall_time_ms}
                        )
                    }
                )
                for name, role in spec.roles.items()
            }
            assert roles == smoke.roles
        else:
            assert spec.roles == smoke.roles
        refuse_over_caps(spec, expand_experiment(spec))
        assert len(expand_experiment(spec)) == len(planned)


def test_example_experiments_preview_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _ = (tmp_path / ".env").write_bytes(b"\xff")
    planned = expand_experiment(load_smoke())

    for path, experiment_id, provider, model in EXAMPLES:
        result = CliRunner().invoke(app, ["run", str(path)])
        preview = f"Offline preflight: {experiment_id}, {provider}/{model}, {len(planned)} runs."
        assert result.exit_code == 0
        assert preview in result.stdout
        assert "Only --live contacts the selected provider." in result.stdout
        assert not (tmp_path / "results").exists()


def test_packaged_smoke_can_preview_luna(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(
        app,
        ["run", "smoke", "--provider", "openai", "--model", "gpt-6-luna"],
    )

    assert result.exit_code == 0
    planned = expand_experiment(load_smoke())
    preview = f"Offline preflight: smoke, openai/gpt-6-luna, {len(planned)} runs."
    assert preview in result.stdout
    assert "Only --live contacts the selected provider." in result.stdout
    assert not (tmp_path / "results").exists()


def test_run_refuses_a_missing_experiment() -> None:
    result = CliRunner().invoke(app, ["run", "missing.yaml"])

    assert result.exit_code == 1
    assert "experiment not found: missing.yaml" in result.output
