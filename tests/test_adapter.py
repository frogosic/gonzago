from pathlib import Path

import pytest

from gonzago.agents.adapter import adapter_for
from gonzago.agents.catalogue import PriceCatalogue

MODEL = "claude-haiku-5-5"


def test_anthropic_openai_mistral_and_gemini_are_registered() -> None:
    anthropic = adapter_for("anthropic")
    openai = adapter_for("openai")
    mistral = adapter_for("mistral")
    gemini = adapter_for("gemini")

    assert anthropic.provider == "anthropic"
    assert openai.provider == "openai"
    assert mistral.provider == "mistral"
    assert gemini.provider == "gemini"
    haiku = anthropic.bounds(
        PriceCatalogue.load().lookup("anthropic", MODEL), max_output_tokens=256
    )
    luna = openai.bounds(
        PriceCatalogue.load().lookup("openai", "gpt-6-luna"), max_output_tokens=256
    )
    small = mistral.bounds(
        PriceCatalogue.load().lookup("mistral", "mistral-small-2603"), max_output_tokens=256
    )
    flash = gemini.bounds(
        PriceCatalogue.load().lookup("gemini", "gemini-3.5-flash-lite"), max_output_tokens=256
    )
    assert (
        haiku.max_output_tokens
        == luna.max_output_tokens
        == small.max_output_tokens
        == flash.max_output_tokens
        == 256
    )
    assert haiku.max_prompt_tokens == 1_048_576
    assert luna.max_prompt_tokens == 1_050_000
    assert small.max_prompt_tokens == 262_144
    assert flash.max_prompt_tokens == 1_048_576
    assert small.cache_categories == flash.cache_categories == frozenset({"cache_read"})


@pytest.mark.parametrize("provider", ["local", "other"])
def test_an_unknown_provider_is_refused(provider: str) -> None:
    with pytest.raises(ValueError, match=f"unknown provider {provider}"):
        _ = adapter_for(provider)


@pytest.mark.parametrize(
    ("provider", "model_id", "message"),
    [
        ("anthropic", MODEL, "direct Anthropic"),
        ("openai", "gpt-6-luna", "direct OpenAI"),
        ("mistral", "mistral-small-2603", "direct Mistral"),
        ("gemini", "gemini-3.5-flash-lite", "direct Gemini"),
    ],
)
def test_bounds_follow_any_complete_card_for_that_provider(
    provider: str, model_id: str, message: str
) -> None:
    card = PriceCatalogue.load().lookup(provider, model_id)
    other = card.model_copy(update={"model": "other-model", "input_ceiling": 80, "max_output": 40})
    bounds = adapter_for(provider).bounds(other, max_output_tokens=40)

    assert (bounds.max_prompt_tokens, bounds.max_output_tokens) == (80, 40)
    with pytest.raises(ValueError, match="max_output_tokens"):
        _ = adapter_for(provider).bounds(other, max_output_tokens=41)
    with pytest.raises(ValueError, match=message):
        _ = adapter_for(provider).bounds(
            other.model_copy(update={"source": "self-hosted"}), max_output_tokens=40
        )


def test_load_key_reads_dotenv_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unused-placeholder")
    adapter = adapter_for("anthropic")

    with pytest.raises(ValueError, match="explicit Anthropic API key"):
        _ = adapter.load_key()

    _ = (tmp_path / ".env").write_text('ANTHROPIC_API_KEY="invalid-test-placeholder"\n')
    assert adapter.load_key() == "invalid-test-placeholder"


def test_openai_load_key_reads_dotenv_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_CUSTOM_HEADERS", raising=False)
    monkeypatch.delenv("OPENAI_ADMIN_KEY", raising=False)
    monkeypatch.delenv("OPENAI_ORG_ID", raising=False)
    monkeypatch.delenv("OPENAI_PROJECT_ID", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unused-placeholder")
    adapter = adapter_for("openai")

    with pytest.raises(ValueError, match="explicit OpenAI API key"):
        _ = adapter.load_key()

    _ = (tmp_path / ".env").write_text('OPENAI_API_KEY="invalid-test-placeholder"\n')
    assert adapter.load_key() == "invalid-test-placeholder"


def test_mistral_load_key_reads_dotenv_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MISTRAL_SA_TOKEN_PATH", raising=False)
    monkeypatch.setenv("MISTRAL_API_KEY", "unused-placeholder")
    adapter = adapter_for("mistral")

    with pytest.raises(ValueError, match="explicit Mistral API key"):
        _ = adapter.load_key()

    _ = (tmp_path / ".env").write_text('MISTRAL_API_KEY="invalid-test-placeholder"\n')
    assert adapter.load_key() == "invalid-test-placeholder"


def test_gemini_load_key_reads_dotenv_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for name in (
        "GOOGLE_GENAI_USE_ENTERPRISE",
        "GOOGLE_GENAI_USE_VERTEXAI",
        "GOOGLE_GEMINI_BASE_URL",
        "GOOGLE_VERTEX_BASE_URL",
        "GOOGLE_GENAI_API_VERSION",
        "GOOGLE_GENAI_HTTP_CLIENT",
        "GOOGLE_GENAI_CLIENT_MODE",
        "GOOGLE_GENAI_REPLAYS_DIRECTORY",
        "GOOGLE_GENAI_REPLAY_ID",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "unused-placeholder")
    monkeypatch.setenv("GOOGLE_API_KEY", "unused-placeholder")
    adapter = adapter_for("gemini")

    with pytest.raises(ValueError, match="explicit Gemini API key"):
        _ = adapter.load_key()

    _ = (tmp_path / ".env").write_text('GOOGLE_API_KEY="unused-placeholder"\n')
    with pytest.raises(ValueError, match="explicit Gemini API key"):
        _ = adapter.load_key()

    _ = (tmp_path / ".env").write_text('GEMINI_API_KEY="invalid-test-placeholder"\n')
    assert adapter.load_key() == "invalid-test-placeholder"
