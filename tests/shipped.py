"""The shipped Haiku experiment, loaded from its file."""

from pathlib import Path

from gonzago.experiments.spec import ExperimentSpec

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
SMOKE = EXPERIMENTS / "smoke.yaml"
RELEASE_SEEDS = tuple(range(1, 21))
EXAMPLES = (
    (EXPERIMENTS / "luna.yaml", "luna", "openai", "gpt-6-luna"),
    (EXPERIMENTS / "mistral.yaml", "mistral", "mistral", "mistral-small-2603"),
    (EXPERIMENTS / "gemini.yaml", "gemini", "gemini", "gemini-3.5-flash-lite"),
    (EXPERIMENTS / "qwen.yaml", "qwen", "local", "Qwen4-35B-A3B"),
)


def load_smoke() -> ExperimentSpec:
    return ExperimentSpec.load(SMOKE)
