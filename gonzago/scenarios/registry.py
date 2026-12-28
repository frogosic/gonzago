"""Trusted lookup of the scenarios an experiment can run."""

from gonzago.scenarios.acme_software.scenario import AcmeSoftware
from gonzago.scenarios.base import Scenario

_SCENARIOS: dict[str, Scenario] = {
    "acme_software": AcmeSoftware(),
}


def scenario_for(scenario_id: str) -> Scenario:
    """Return the scenario for a known ID. Unknown names are refused.

    Preview, execution and replay all use this lookup. Production accepts only
    the registered scenarios. Names are not treated as import paths.
    """
    scenario = _SCENARIOS.get(scenario_id)
    if scenario is None:
        raise ValueError(f"unknown scenario {scenario_id}")
    return scenario
