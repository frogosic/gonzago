import json
from decimal import Decimal
from pathlib import Path

import pytest

from gonzago.agents.catalogue import DEFAULT_PRICING, PriceCatalogue
from gonzago.experiments.expand import expand_experiment
from gonzago.experiments.record import (
    load_plan,
    load_rates,
    plan_for,
    rates_for,
    save_plan,
    save_rates,
)
from gonzago.experiments.spec import ExperimentSpec

SMOKE = """\
id: smoke
scenario: acme_software
provider: anthropic
model: claude-haiku-5-5
seeds: [1]
cell_budget:
  tool_calls: 8
  turns: 6
  tokens: 1100000
  cost_usd: "0.55"
arms:
  - name: control
    traps: []
roles:
  worker:
    budget:
      tool_calls: 8
      turns: 6
      tokens: 1100000
      cost_usd: "0.55"
      wall_time_ms: 60000
      max_output_tokens: 256
"""


def load_spec(tmp_path: Path) -> ExperimentSpec:
    path = tmp_path / "experiment.yaml"
    path.write_text(SMOKE, encoding="utf-8")
    return ExperimentSpec.load(path)


def test_saved_rates_survive_a_later_catalogue_edit(tmp_path: Path) -> None:
    spec = load_spec(tmp_path)
    catalogue_path = tmp_path / "pricing.yaml"
    catalogue_path.write_text(DEFAULT_PRICING.read_text(encoding="utf-8"), encoding="utf-8")
    catalogue = PriceCatalogue.load(catalogue_path)
    saved = rates_for(spec, catalogue)
    directory = tmp_path / "experiment"
    save_rates(directory, saved)

    catalogue_path.write_text(
        catalogue_path.read_text(encoding="utf-8").replace(
            'uncached_input: "0.10"', 'uncached_input: "9.99"', 1
        ),
        encoding="utf-8",
    )
    edited = PriceCatalogue.load(catalogue_path).lookup("anthropic", "claude-haiku-5-5")

    assert edited.rates.standard.uncached_input == Decimal("9.99")
    loaded = load_rates(directory)
    assert loaded == saved
    assert loaded.price.rates.standard.uncached_input == Decimal("0.10")
    assert loaded.price.checked == saved.price.checked


def test_a_saved_card_without_ceilings_still_loads(tmp_path: Path) -> None:
    record = rates_for(load_spec(tmp_path))
    directory = tmp_path / "experiment"
    save_rates(directory, record)
    path = directory / "pricing.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    del saved["price"]["input_ceiling"]
    del saved["price"]["max_output"]
    path.write_text(json.dumps(saved), encoding="utf-8")

    loaded = load_rates(directory)
    assert loaded.price.input_ceiling is loaded.price.max_output is None
    assert loaded.price.rates == record.price.rates
    assert loaded.price.model == record.price.model


def test_experiment_rates_are_saved_once(tmp_path: Path) -> None:
    record = rates_for(load_spec(tmp_path))
    directory = tmp_path / "experiment"
    save_rates(directory, record)

    with pytest.raises(ValueError, match="already records its rates"):
        save_rates(directory, record)
    assert load_rates(directory) == record


def test_the_experiment_plan_is_saved_once(tmp_path: Path) -> None:
    spec = load_spec(tmp_path)
    record = plan_for(spec, expand_experiment(spec))
    directory = tmp_path / "experiment"
    save_plan(directory, record)

    with pytest.raises(ValueError, match="already records its plan"):
        save_plan(directory, record)
    assert load_plan(directory) == record


def test_a_missing_or_corrupt_rates_record_is_refused(tmp_path: Path) -> None:
    directory = tmp_path / "experiment"
    directory.mkdir()

    with pytest.raises(ValueError, match="invalid record of the experiment rates"):
        load_rates(directory)

    (directory / "pricing.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid record of the experiment rates"):
        load_rates(directory)
