from datetime import date
from decimal import Decimal, localcontext
from pathlib import Path

import pytest
import yaml
from pydantic_core import ValidationError

from gonzago.agents.catalogue import PriceCatalogue, describe_price, public_source
from gonzago.agents.pricing import Rates, TokenUsage

HAIKU = "claude-haiku-5-5"
LUNA = "gpt-6-luna"
SMALL = "mistral-small-2603"
FLASH = "gemini-3.5-flash-lite"
QWEN = "Qwen4-35B-A3B"
HEADER = "unit: USD_per_million_tokens\nmodels:\n"
ENTRY = """\
  - provider: example
    model: small:1
    source: https://example.com/pricing
    checked: 2026-12-01
    input_ceiling: 8192
    max_output: 2048
    rates:
      standard:
        uncached_input: "0.15"
        output: "1.20"
"""


def load(tmp_path: Path, text: str) -> PriceCatalogue:
    path = tmp_path / "custom.yaml"
    path.write_text(text, encoding="utf-8")
    return PriceCatalogue.load(path)


def test_bundled_haiku_rates_and_source() -> None:
    catalogue = PriceCatalogue.load()
    assert catalogue.unit == "USD_per_million_tokens"
    entry = catalogue.lookup("anthropic", HAIKU)
    assert str(entry.source) == "https://platform.claude.com/docs/en/about-claude/pricing"
    assert entry.checked == date(2026, 12, 20)
    assert (entry.input_ceiling, entry.max_output) == (1_048_576, 128_000)
    assert entry.rates.standard_prompt_limit == 100_000
    assert entry.rates.standard == Rates(
        uncached_input=Decimal("0.10"),
        output=Decimal("0.50"),
        cache_read=Decimal("0.01"),
        cache_write_5m=Decimal("0.125"),
        cache_write_1h=Decimal("0.20"),
    )
    assert entry.rates.long_prompt == Rates(
        uncached_input=Decimal("0.50"),
        output=Decimal("2.50"),
        cache_read=Decimal("0.05"),
        cache_write_5m=Decimal("0.625"),
        cache_write_1h=Decimal("1.00"),
    )
    assert PriceCatalogue.model_validate_json(catalogue.model_dump_json()) == catalogue
    preview = describe_price(entry)
    assert preview.startswith("anthropic/claude-haiku-5-5\n")
    assert "Standard rates USD per million tokens: input 0.10, output 0.50" in preview
    assert "Long-prompt rates USD per million tokens: input 0.50, output 2.50" in preview
    assert "Rates checked 2026-12-20:" in preview


def test_bundled_luna_rates_and_source() -> None:
    catalogue = PriceCatalogue.load()
    entry = catalogue.lookup("openai", LUNA)
    assert str(entry.source) == "https://developers.openai.com/api/docs/pricing"
    assert entry.checked == date(2026, 12, 21)
    assert (entry.input_ceiling, entry.max_output) == (1_050_000, 128_000)
    assert entry.rates.standard_prompt_limit == 272_000
    assert entry.rates.standard == Rates(
        uncached_input=Decimal("0.10"),
        output=Decimal("0.50"),
        cache_read=Decimal("0.01"),
    )
    assert entry.rates.long_prompt == Rates(
        uncached_input=Decimal("0.20"),
        output=Decimal("0.75"),
        cache_read=Decimal("0.02"),
    )
    preview = describe_price(entry)
    assert preview.startswith("openai/gpt-6-luna\n")
    assert "Standard rates USD per million tokens: input 0.10, output 0.50" in preview
    assert "Long-prompt rates USD per million tokens: input 0.20, output 0.75" in preview
    assert "cache write" not in preview
    assert "Rates checked 2026-12-21:" in preview


def test_bundled_small_rates_and_source() -> None:
    catalogue = PriceCatalogue.load()
    entry = catalogue.lookup("mistral", SMALL)
    assert str(entry.source) == "https://docs.mistral.ai/inference/pricing"
    assert entry.checked == date(2026, 12, 22)
    assert (entry.input_ceiling, entry.max_output) == (262_144, 262_144)
    assert entry.rates.standard_prompt_limit is None
    assert entry.rates.long_prompt is None
    assert entry.rates.standard == Rates(
        uncached_input=Decimal("0.15"),
        output=Decimal("0.60"),
        cache_read=Decimal("0.015"),
    )
    preview = describe_price(entry)
    assert preview.startswith("mistral/mistral-small-2603\n")
    assert (
        "Standard rates USD per million tokens: input 0.15, output 0.60, cache read 0.015"
        in preview
    )
    assert "Long-prompt rates" not in preview
    assert "cache write" not in preview
    assert "Rates checked 2026-12-22:" in preview


def test_bundled_flash_lite_rates_and_source() -> None:
    catalogue = PriceCatalogue.load()
    entry = catalogue.lookup("gemini", FLASH)
    assert str(entry.source) == "https://ai.google.dev/gemini-api/docs/pricing"
    assert entry.checked == date(2026, 12, 22)
    assert (entry.input_ceiling, entry.max_output) == (1_048_576, 65_536)
    assert entry.rates.standard_prompt_limit is None
    assert entry.rates.long_prompt is None
    assert entry.rates.standard == Rates(
        uncached_input=Decimal("0.30"),
        output=Decimal("2.50"),
        cache_read=Decimal("0.03"),
    )
    preview = describe_price(entry)
    assert preview.startswith("gemini/gemini-3.5-flash-lite\n")
    assert (
        "Standard rates USD per million tokens: input 0.30, output 2.50, cache read 0.03" in preview
    )
    assert "Long-prompt rates" not in preview
    assert "cache write" not in preview
    assert "Rates checked 2026-12-22:" in preview


def test_bundled_qwen_rates_and_source() -> None:
    catalogue = PriceCatalogue.load()
    entry = catalogue.lookup("local", QWEN)
    assert entry.source == "self-hosted"
    assert entry.checked == date(2026, 12, 22)
    assert (entry.input_ceiling, entry.max_output) == (1_048_576, 262_144)
    assert entry.rates.standard_prompt_limit is None
    assert entry.rates.long_prompt is None
    assert entry.rates.standard == Rates(
        uncached_input=Decimal(0),
        output=Decimal(0),
        cache_read=Decimal(0),
    )
    preview = describe_price(entry)
    assert preview.startswith("local/Qwen4-35B-A3B\n")
    assert "Standard rates USD per million tokens: input 0, output 0, cache read 0" in preview
    assert "Long-prompt rates" not in preview
    assert "cache write" not in preview
    assert "Rates checked 2026-12-22: self-hosted" in preview


def test_haiku_threshold_includes_cache_hits() -> None:
    card = PriceCatalogue.load().lookup("anthropic", HAIKU).rates
    at = TokenUsage(uncached_input=90_000, cache_read=10_000, output=1_000)
    over = TokenUsage(uncached_input=90_000, cache_read=10_001, output=1_000)
    assert card.cost_usd(at) == Decimal("0.0096")
    assert card.cost_usd(over) == Decimal("0.04800005")


def test_luna_threshold_includes_cache_hits() -> None:
    card = PriceCatalogue.load().lookup("openai", LUNA).rates
    at = TokenUsage(uncached_input=262_000, cache_read=10_000, output=1_000)
    over = TokenUsage(uncached_input=262_000, cache_read=10_001, output=1_000)
    assert card.cost_usd(at) == Decimal("0.0268")
    assert card.cost_usd(over) == Decimal("0.05335002")


def test_small_cache_reads_use_the_discounted_rate() -> None:
    card = PriceCatalogue.load().lookup("mistral", SMALL).rates
    uncached = TokenUsage(uncached_input=1_000_000, output=0)
    cached = TokenUsage(uncached_input=0, cache_read=1_000_000, output=0)
    mixed = TokenUsage(uncached_input=1_000, cache_read=1_000, output=100)
    assert card.cost_usd(uncached) == Decimal("0.15")
    assert card.cost_usd(cached) == Decimal("0.015")
    assert card.cost_usd(mixed) == Decimal("0.000225")


def test_flash_lite_cache_reads_use_the_listed_rate() -> None:
    card = PriceCatalogue.load().lookup("gemini", FLASH).rates
    uncached = TokenUsage(uncached_input=1_000_000, output=0)
    cached = TokenUsage(uncached_input=0, cache_read=1_000_000, output=0)
    mixed = TokenUsage(uncached_input=1_000, cache_read=1_000, output=100)
    assert card.cost_usd(uncached) == Decimal("0.30")
    assert card.cost_usd(cached) == Decimal("0.03")
    assert card.cost_usd(mixed) == Decimal("0.000580")


def test_custom_catalogue_is_authoritative_and_provider_specific(tmp_path: Path) -> None:
    other = ENTRY.replace("provider: example", "provider: local").replace('"0.15"', "0")
    other = other.replace('"1.20"', "0")
    catalogue = load(tmp_path, HEADER + ENTRY + other)
    usage = TokenUsage(uncached_input=1_000_000, output=0)
    assert catalogue.lookup("example", "small:1").rates.cost_usd(usage) == Decimal("0.15")
    assert catalogue.lookup("local", "small:1").rates.cost_usd(usage) == 0
    with pytest.raises(ValueError, match="no pricing"):
        _ = catalogue.lookup("anthropic", HAIKU)


OPENAI_PAIR = """\
  - provider: openai
    model: gpt-test-a
    source: https://example.com/pricing
    checked: 2026-12-22
    input_ceiling: 20000
    max_output: 512
    rates:
      standard_prompt_limit: 272000
      standard:
        uncached_input: "0.10"
        output: "0.50"
        cache_read: "0.01"
      long_prompt:
        uncached_input: "0.20"
        output: "0.75"
        cache_read: "0.02"
  - provider: openai
    model: gpt-test-b
    source: https://example.com/pricing
    checked: 2026-12-22
    input_ceiling: 40000
    max_output: 512
    rates:
      standard_prompt_limit: 272000
      standard:
        uncached_input: "0.30"
        output: "0.60"
        cache_read: "0.03"
      long_prompt:
        uncached_input: "0.40"
        output: "0.90"
        cache_read: "0.04"
"""


def test_one_file_can_add_two_models_for_one_provider(tmp_path: Path) -> None:
    path = tmp_path / "custom.yaml"
    _ = path.write_text(HEADER + OPENAI_PAIR, encoding="utf-8")
    catalogue = PriceCatalogue.load_with_overlay(path)
    first = catalogue.lookup("openai", "gpt-test-a")
    second = catalogue.lookup("openai", "gpt-test-b")

    assert (first.input_ceiling, first.max_output) == (20_000, 512)
    assert first.rates.standard.uncached_input == Decimal("0.10")
    assert (second.input_ceiling, second.max_output) == (40_000, 512)
    assert second.rates.standard.uncached_input == Decimal("0.30")
    assert catalogue.lookup("openai", LUNA).input_ceiling == 1_050_000
    assert catalogue.lookup("anthropic", HAIKU).input_ceiling == 1_048_576


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("    input_ceiling: 8192\n", ""),
        ("    max_output: 2048\n", ""),
        ("input_ceiling: 8192", "input_ceiling: 0"),
        ("max_output: 2048", "max_output: 0"),
    ],
)
def test_a_card_needs_positive_ceilings(tmp_path: Path, old: str, new: str) -> None:
    with pytest.raises(ValidationError):
        load(tmp_path, (HEADER + ENTRY).replace(old, new, 1))


def test_a_user_file_merges_over_the_bundled_catalogue(tmp_path: Path) -> None:
    path = tmp_path / "custom.yaml"
    _ = path.write_text(HEADER + ENTRY, encoding="utf-8")
    catalogue = PriceCatalogue.load_with_overlay(path)
    usage = TokenUsage(uncached_input=1_000_000, output=0)

    assert catalogue.lookup("anthropic", HAIKU).rates.standard.uncached_input == Decimal("0.10")
    assert catalogue.lookup("openai", LUNA).rates.standard.uncached_input == Decimal("0.10")
    assert catalogue.lookup("example", "small:1").rates.cost_usd(usage) == Decimal("0.15")
    assert PriceCatalogue.load_with_overlay() == PriceCatalogue.load()


def test_a_user_file_replaces_a_matching_bundled_model(tmp_path: Path) -> None:
    path = tmp_path / "custom.yaml"
    overlay = (
        HEADER
        + """\
  - provider: anthropic
    model: claude-haiku-5-5
    source: https://example.com/pricing
    checked: 2026-12-21
    input_ceiling: 1048576
    max_output: 128000
    rates:
      standard:
        uncached_input: "9.99"
        output: "1.20"
"""
    )
    _ = path.write_text(overlay, encoding="utf-8")
    entry = PriceCatalogue.load_with_overlay(path).lookup("anthropic", HAIKU)

    assert entry.rates.standard.uncached_input == Decimal("9.99")
    assert str(entry.source) == "https://example.com/pricing"
    assert entry.checked == date(2026, 12, 21)


def test_a_user_file_with_a_different_unit_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "custom.yaml"
    text = (HEADER + ENTRY).replace("USD_per_million_tokens", "USD_per_token")
    _ = path.write_text(text, encoding="utf-8")
    with pytest.raises(ValidationError):
        _ = PriceCatalogue.load_with_overlay(path)


def test_merged_catalogues_must_share_a_unit() -> None:
    bundled = PriceCatalogue.load()
    overlay = PriceCatalogue.model_construct(unit="USD_per_token", models=bundled.models)
    with pytest.raises(ValueError, match="pricing unit"):
        _ = bundled.merged_with(overlay)


def test_a_merged_catalogue_still_refuses_an_unpriced_model(tmp_path: Path) -> None:
    path = tmp_path / "custom.yaml"
    _ = path.write_text(HEADER + ENTRY, encoding="utf-8")
    catalogue = PriceCatalogue.load_with_overlay(path)
    with pytest.raises(ValueError, match="no pricing"):
        _ = catalogue.lookup("example", "missing")


@pytest.mark.parametrize("model", ["claude-haiku", HAIKU.upper(), HAIKU + "-latest"])
def test_lookup_requires_exact_model(model: str) -> None:
    with pytest.raises(ValueError, match="no pricing"):
        _ = PriceCatalogue.load().lookup("anthropic", model)


@pytest.mark.parametrize("model", ["mistral-small", SMALL.upper(), "mistral-small-latest"])
def test_mistral_lookup_requires_exact_model(model: str) -> None:
    with pytest.raises(ValueError, match="no pricing"):
        _ = PriceCatalogue.load().lookup("mistral", model)


@pytest.mark.parametrize(
    "model", ["gemini-3.5-flash", FLASH.upper(), "gemini-3.5-flash-lite-latest"]
)
def test_gemini_lookup_requires_exact_model(model: str) -> None:
    with pytest.raises(ValueError, match="no pricing"):
        _ = PriceCatalogue.load().lookup("gemini", model)


def test_ambiguous_rates_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="duplicate pricing"):
        load(tmp_path, HEADER + ENTRY * 2)
    with pytest.raises(yaml.constructor.ConstructorError, match="repeated key"):
        load(tmp_path, HEADER + ENTRY + "        output: 0\n")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("USD_per_million_tokens", "USD_per_token"),
        ("2026-12-01", "unknown"),
        ("https://example.com/pricing", "not-a-url"),
        ("https://example.com/pricing", "https://user:placeholder@example.com/pricing"),
        ("https://example.com/pricing", "https://example.com/pricing?api_key=placeholder"),
        ("https://example.com/pricing", "https://example.com/pricing#placeholder"),
        ("small:1", "invalid name"),
        ('"0.15"', "0.15"),
        ("output:", "outputs:"),
        ("rates:", "extra: true\n    rates:"),
    ],
)
def test_bad_catalogue_is_rejected(tmp_path: Path, old: str, new: str) -> None:
    with pytest.raises(ValidationError):
        load(tmp_path, (HEADER + ENTRY).replace(old, new))


LOCAL = """\
  - provider: ollama
    model: "local:1"
    source: self-hosted
    checked: 2026-12-19
    input_ceiling: 8192
    max_output: 2048
    rates:
      standard:
        uncached_input: 0
        output: 0
"""


def test_compute_is_separate_from_token_charges(tmp_path: Path) -> None:
    catalogue = load(tmp_path, HEADER + LOCAL + '    compute_usd_per_hour: "0.50"\n')
    entry = PriceCatalogue.model_validate_json(catalogue.model_dump_json()).lookup(
        "ollama", "local:1"
    )
    assert entry.rates.cost_usd(TokenUsage(uncached_input=500, output=20)) == 0
    with localcontext() as context:
        context.prec = 3
        assert entry.compute_cost_usd(model_duration_ms=36_003.6) == Decimal("0.0050005")
        assert entry.compute_cost_usd(model_duration_ms=0) == 0


def test_unconfigured_compute_is_not_zero(tmp_path: Path) -> None:
    entry = load(tmp_path, HEADER + LOCAL).lookup("ollama", "local:1")
    assert entry.compute_cost_usd(model_duration_ms=3_600_000) is None
    free = load(tmp_path, HEADER + LOCAL + "    compute_usd_per_hour: 0\n")
    assert free.lookup("ollama", "local:1").compute_cost_usd(model_duration_ms=3_600_000) == 0


@pytest.mark.parametrize("rate", ["-1", "true", "0.50", '"NaN"', '"Infinity"'])
def test_invalid_hourly_rates_are_rejected(tmp_path: Path, rate: str) -> None:
    with pytest.raises(ValidationError, match="compute_usd_per_hour"):
        load(tmp_path, HEADER + LOCAL + f"    compute_usd_per_hour: {rate}\n")


@pytest.mark.parametrize("duration", [-1, True, float("inf"), float("nan")])
def test_invalid_duration_is_rejected(tmp_path: Path, duration: float) -> None:
    entry = load(tmp_path, HEADER + LOCAL).lookup("ollama", "local:1")
    with pytest.raises(ValueError, match="duration"):
        entry.compute_cost_usd(model_duration_ms=duration)


def test_publication_redacts_a_credential_bearing_source() -> None:
    entry = PriceCatalogue.load().lookup("anthropic", HAIKU)
    dirty = entry.model_copy(
        update={"source": "https://user:placeholder@example.com/pricing?api_key=placeholder#frag"}
    )
    preview = describe_price(dirty)

    assert public_source(dirty.source) == "redacted"
    assert "placeholder" not in preview
    assert "redacted" in preview


@pytest.mark.parametrize(
    "source",
    [
        "https://platform.claude.com/docs/en/about-claude/pricing",
        "https://developers.openai.com/api/docs/pricing",
        "https://docs.mistral.ai/inference/pricing",
        "https://ai.google.dev/gemini-api/docs/pricing",
        "self-hosted",
    ],
)
def test_a_bundled_source_is_published_in_full(source: str) -> None:
    assert source in {str(entry.source) for entry in PriceCatalogue.load().models}
    assert public_source(source) == source


@pytest.mark.parametrize(
    ("source", "site"),
    [
        ("https://example.com/share/placeholder", "https://example.com/"),
        ("https://example.com/placeholder/", "https://example.com/"),
        ("https://example.com:8443/placeholder", "https://example.com:8443/"),
        ("http://127.0.0.1:8080/placeholder", "http://127.0.0.1:8080/"),
        ("http://[::1]:8080/placeholder", "http://[::1]:8080/"),
        ("https://example.com", "https://example.com/"),
        # Close to a bundled source, but not one.
        ("https://docs.mistral.ai/inference/pricing/placeholder", "https://docs.mistral.ai/"),
        ("https://docs.mistral.ai/placeholder", "https://docs.mistral.ai/"),
        ("http://docs.mistral.ai/inference/pricing", "http://docs.mistral.ai/"),
    ],
)
def test_only_the_site_of_a_custom_source_is_published(
    tmp_path: Path, source: str, site: str
) -> None:
    text = (HEADER + ENTRY).replace("https://example.com/pricing", source)
    entry = load(tmp_path, text).lookup("example", "small:1")

    assert public_source(entry.source) == site
    assert describe_price(entry).endswith(f"Rates checked 2026-12-01: {site}")
