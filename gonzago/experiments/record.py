"""Write-once experiment records: the rates used, kept after later catalogue edits."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from gonzago.agents.catalogue import ModelPrice, PriceCatalogue
from gonzago.experiments.spec import ExperimentSpec, Identifier


class ExperimentRates(BaseModel):
    """The price card an experiment used. Later catalogue edits cannot change it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_id: Identifier
    unit: Literal["USD_per_million_tokens"]
    price: ModelPrice


_RATES = TypeAdapter(ExperimentRates)


def rates_for(spec: ExperimentSpec, catalogue: PriceCatalogue | None = None) -> ExperimentRates:
    """Look up the rates this experiment will use, from the catalogue in force now."""
    prices = PriceCatalogue.load() if catalogue is None else catalogue
    return ExperimentRates(
        experiment_id=spec.id,
        unit=prices.unit,
        price=prices.lookup(spec.provider, spec.model),
    )


def save_rates(directory: Path, record: ExperimentRates) -> None:
    """Save the rates once. A second write is refused."""
    path = directory / "pricing.json"
    if path.exists():
        raise ValueError(f"experiment {record.experiment_id} already records its rates")
    directory.mkdir(parents=True, exist_ok=True)
    partial = path.with_name("pricing.json.partial")
    partial.write_bytes(_RATES.dump_json(record))
    partial.replace(path)


def load_rates(directory: Path) -> ExperimentRates:
    path = directory / "pricing.json"
    try:
        return _RATES.validate_json(path.read_bytes())
    except (OSError, ValidationError) as error:
        raise ValueError(f"{path}: invalid record of the experiment rates") from error
