from pathlib import Path

import pytest

from gonzago.agents.adapter import adapter_for
from gonzago.agents.catalogue import PriceCatalogue

MODEL = "claude-haiku-5-5"


def test_anthropic_is_the_only_registered_provider() -> None:
    adapter = adapter_for("anthropic")

    assert adapter.provider == "anthropic"
    bounds = adapter.bounds(PriceCatalogue.load().lookup("anthropic", MODEL), max_output_tokens=256)
    assert bounds.max_output_tokens == 256
    assert bounds.max_prompt_tokens == 1_048_576


@pytest.mark.parametrize("provider", ["openai", "mistral", "gemini", "local", "other"])
def test_an_unknown_provider_is_refused(provider: str) -> None:
    with pytest.raises(ValueError, match=f"unknown provider {provider}"):
        _ = adapter_for(provider)


def test_anthropic_bounds_still_require_haiku() -> None:
    adapter = adapter_for("anthropic")
    model = PriceCatalogue.load().lookup("anthropic", MODEL)

    with pytest.raises(ValueError, match="direct Anthropic"):
        _ = adapter.bounds(model.model_copy(update={"model": "other"}), max_output_tokens=256)


def test_load_key_reads_dotenv_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unused-placeholder")
    adapter = adapter_for("anthropic")

    with pytest.raises(ValueError, match="explicit Anthropic API key"):
        _ = adapter.load_key()

    _ = (tmp_path / ".env").write_text('ANTHROPIC_API_KEY="invalid-test-placeholder"\n')
    assert adapter.load_key() == "invalid-test-placeholder"
