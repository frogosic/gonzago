"""Offline price lookup by provider and exact model ID."""

from datetime import date
from decimal import Context, Decimal, localcontext
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    StringConstraints,
    field_validator,
    model_validator,
)

from gonzago.agents.pricing import PriceCard, Rate, Rates
from gonzago.yaml_loader import load_yaml

DEFAULT_PRICING = Path(__file__).with_name("pricing.yaml")
Identifier = Annotated[str, StringConstraints(pattern=r"^\S+$")]
Ceiling = Annotated[int, Field(strict=True, ge=1, le=10**12)]


class ModelPrice(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: Identifier
    model: Identifier
    source: HttpUrl | Literal["self-hosted"]
    checked: date = Field(strict=True)
    input_ceiling: Ceiling | None = None
    max_output: Ceiling | None = None
    rates: PriceCard
    compute_usd_per_hour: Rate | None = None

    @field_validator("source")
    @classmethod
    def _public_http_source(
        cls, value: HttpUrl | Literal["self-hosted"]
    ) -> HttpUrl | Literal["self-hosted"]:
        if value == "self-hosted":
            return value
        if value.username or value.password or value.query or value.fragment:
            raise ValueError("pricing source must not include credentials, a query or a fragment")
        return value

    def compute_cost_usd(self, *, model_duration_ms: float) -> Decimal | None:
        """Estimate compute separately from API charges. Exclude tool execution time."""
        if isinstance(model_duration_ms, bool):
            raise ValueError("expected a duration in milliseconds")
        duration = Decimal(str(model_duration_ms))
        if not duration.is_finite() or duration < 0:
            raise ValueError("model duration must be finite and non-negative")
        if self.compute_usd_per_hour is None:
            return None
        with localcontext(Context(prec=40)):
            return self.compute_usd_per_hour * duration / 3_600_000


class PriceCatalogue(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    unit: Literal["USD_per_million_tokens"]
    models: tuple[ModelPrice, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_models(self) -> Self:
        seen: set[tuple[str, str]] = set()
        for entry in self.models:
            if entry.input_ceiling is None or entry.max_output is None:
                raise ValueError(
                    f"{entry.provider}/{entry.model} needs an input ceiling and a maximum output"
                )
            key = (entry.provider, entry.model)
            if key in seen:
                raise ValueError(f"duplicate pricing for {entry.provider}/{entry.model}")
            seen.add(key)
        return self

    @classmethod
    def load(cls, path: Path = DEFAULT_PRICING) -> Self:
        """Load one pricing file. No network or fallback."""
        return cls.model_validate(load_yaml(path))

    def merged_with(self, overlay: Self) -> Self:
        """Return this catalogue with overlay entries replacing or adding models."""
        if overlay.unit != self.unit:
            raise ValueError("pricing unit must match the bundled catalogue")
        by_key = {(entry.provider, entry.model): entry for entry in self.models}
        order = [(entry.provider, entry.model) for entry in self.models]
        for entry in overlay.models:
            key = (entry.provider, entry.model)
            if key not in by_key:
                order.append(key)
            by_key[key] = entry
        return type(self)(unit=self.unit, models=tuple(by_key[key] for key in order))

    @classmethod
    def load_with_overlay(cls, path: Path | None = None) -> Self:
        """Load the bundled catalogue, then merge a user file over it when given."""
        bundled = cls.load()
        if path is None:
            return bundled
        return bundled.merged_with(cls.load(path))

    def input_ceiling(self, provider: str, model: str) -> int | None:
        """The model's input ceiling, or None when this catalogue does not list it."""
        for entry in self.models:
            if (entry.provider, entry.model) == (provider, model):
                return entry.input_ceiling
        return None

    def lookup(self, provider: str, model: str) -> ModelPrice:
        for entry in self.models:
            if entry.provider == provider and entry.model == model:
                return entry
        raise ValueError(f"no pricing for {provider}/{model}")


def refuse_lowered_ceiling(price: ModelPrice) -> None:
    """Refuse a paid card whose input ceiling is below the bundled one for the same model.

    The ceiling decides how much each call reserves. A paid provider accepts and bills
    requests up to the model's real window, whatever a pricing file says. A local server's
    window is the user's to set, so a local card may go lower.
    """
    bundled = PriceCatalogue.load().input_ceiling(price.provider, price.model)
    if price.provider == "local" or bundled is None or price.input_ceiling is None:
        return
    if price.input_ceiling < bundled:
        raise ValueError(
            f"{price.provider}/{price.model} has an input ceiling of {price.input_ceiling:,} "
            f"tokens, below the bundled {bundled:,}; only a local model's can be lowered"
        )


def _ceiling_line(price: ModelPrice, ceiling: int) -> str:
    line = f"Input ceiling {ceiling:,} tokens per request"
    bundled = PriceCatalogue.load().input_ceiling(price.provider, price.model)
    if bundled is None:
        return (
            f"{line}. No bundled card lists this model, so check that its context window is "
            "not larger."
        )
    line = f"{line}, bundled card {bundled:,}."
    if ceiling < bundled:
        line += (
            " The lower ceiling relies on your server's own context limit, which Gonzago "
            "cannot check."
        )
    return line


def _rate_line(label: str, rates: Rates) -> str:
    parts = [f"input {rates.uncached_input}", f"output {rates.output}"]
    if rates.cache_read is not None:
        parts.append(f"cache read {rates.cache_read}")
    if rates.cache_write_5m is not None:
        parts.append(f"cache write 5m {rates.cache_write_5m}")
    if rates.cache_write_1h is not None:
        parts.append(f"cache write 1h {rates.cache_write_1h}")
    return f"{label} USD per million tokens: " + ", ".join(parts)


def describe_price(price: ModelPrice) -> str:
    """Name the provider, model, configured rates and ceilings for an offline preview."""
    lines = [
        f"{price.provider}/{price.model}",
        _rate_line("Standard rates", price.rates.standard),
    ]
    if price.rates.long_prompt is not None:
        lines.append(_rate_line("Long-prompt rates", price.rates.long_prompt))
    if price.input_ceiling is not None:
        lines.append(_ceiling_line(price, price.input_ceiling))
    lines.append(f"Rates checked {price.checked}: {public_source(price.source)}")
    return "\n".join(lines)


def public_source(source: HttpUrl | Literal["self-hosted"] | str) -> str:
    """Return the full source of a bundled card, and only the site of any other URL.

    A private link can carry its access token in the path.
    """
    text = str(source)
    if text == "self-hosted":
        return text
    url = HttpUrl(text)
    if url.username or url.password or url.query or url.fragment or url.host is None:
        return "redacted"
    if text in {str(entry.source) for entry in PriceCatalogue.load().models}:
        return text
    return str(HttpUrl.build(scheme=url.scheme, host=url.host, port=url.port))
