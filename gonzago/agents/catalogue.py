"""Offline price lookup by provider and exact model ID."""

from datetime import date
from decimal import Context, Decimal, localcontext
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, StringConstraints, model_validator

from gonzago.agents.pricing import PriceCard, Rate
from gonzago.yaml_loader import load_yaml

DEFAULT_PRICING = Path(__file__).with_name("pricing.yaml")
Identifier = Annotated[str, StringConstraints(pattern=r"^\S+$")]


class ModelPrice(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: Identifier
    model: Identifier
    source: HttpUrl | Literal["self-hosted"]
    checked: date = Field(strict=True)
    rates: PriceCard
    compute_usd_per_hour: Rate | None = None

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
            key = (entry.provider, entry.model)
            if key in seen:
                raise ValueError(f"duplicate pricing for {entry.provider}/{entry.model}")
            seen.add(key)
        return self

    @classmethod
    def load(cls, path: Path = DEFAULT_PRICING) -> Self:
        """An explicit file replaces the bundled catalogue; no network or fallback."""
        return cls.model_validate(load_yaml(path))

    def lookup(self, provider: str, model: str) -> ModelPrice:
        for entry in self.models:
            if entry.provider == provider and entry.model == model:
                return entry
        raise ValueError(f"no pricing for {provider}/{model}")
