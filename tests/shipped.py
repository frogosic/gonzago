"""The shipped Haiku experiment, loaded from its file."""

from pathlib import Path

from gonzago.experiments.spec import ExperimentSpec

SMOKE = Path(__file__).resolve().parents[1] / "experiments" / "smoke.yaml"
RELEASE_SEEDS = tuple(range(1, 21))


def load_smoke() -> ExperimentSpec:
    return ExperimentSpec.load(SMOKE)
