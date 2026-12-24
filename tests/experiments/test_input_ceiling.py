"""A pricing file cannot lower what a paid call reserves. A local card can."""

import json
from pathlib import Path

import httpx2
import pytest
from typer.testing import CliRunner

from gonzago.agents.budget import ReservationExceeded
from gonzago.agents.catalogue import PriceCatalogue, describe_price
from gonzago.cli import app
from gonzago.events.store import RunLog
from gonzago.experiments.runner import run_experiment
from gonzago.grading.regrade import regrade_experiment
from gonzago.reports.render import write_report
from tests.agents.test_deadline import BASE, KEY, MODELS, RUNS, SkippingClock, load
from tests.agents.test_reply_errors import reply

PAID = [provider for provider in MODELS if provider != "local"]
BUNDLED = {
    "anthropic": 1_048_576,
    "openai": 1_050_000,
    "mistral": 262_144,
    "gemini": 1_048_576,
    "local": 1_048_576,
}


@pytest.fixture(autouse=True)
def isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for name in (
        "ANTHROPIC_CUSTOM_HEADERS",
        "OPENAI_BASE_URL",
        "OPENAI_CUSTOM_HEADERS",
        "OPENAI_ADMIN_KEY",
        "OPENAI_ORG_ID",
        "OPENAI_PROJECT_ID",
    ):
        monkeypatch.delenv(name, raising=False)


def with_ceiling(provider: str, ceiling: int) -> PriceCatalogue:
    bundled = PriceCatalogue.load()
    card = bundled.lookup(provider, MODELS[provider])
    card = card.model_copy(update={"input_ceiling": ceiling})
    return bundled.merged_with(bundled.model_copy(update={"models": (card,)}))


def pricing_file(provider: str, ceiling: int) -> str:
    """A user's pricing file holding only this model's card. YAML reads JSON too."""
    card = with_ceiling(provider, ceiling).lookup(provider, MODELS[provider])
    data = card.model_dump(mode="json", exclude_none=True)
    text = json.dumps({"unit": "USD_per_million_tokens", "models": [data]})
    # A date must be a plain YAML date, not a string.
    checked = data["checked"]
    path = Path(f"{provider}-pricing.yaml")
    path.write_text(text.replace(f'"{checked}"', str(checked)), encoding="utf-8")
    return str(path)


def commands(tmp_path: Path, provider: str, ceiling: int) -> list[list[str]]:
    load(tmp_path, provider)
    pricing = ["--pricing", pricing_file(provider, ceiling)]
    chosen = ["--provider", provider, "--model", MODELS[provider]]
    return [["run", "experiment.yaml", *pricing], ["check-worker", *chosen, *pricing]]


def never(request: httpx2.Request) -> httpx2.Response:
    pytest.fail("a request was sent")


@pytest.mark.parametrize("provider", PAID)
def test_a_lowered_paid_ceiling_is_refused_before_any_request(
    tmp_path: Path, provider: str
) -> None:
    lowered = BUNDLED[provider] - 1
    for command in commands(tmp_path, provider, lowered):
        result = CliRunner().invoke(app, command)
        assert result.exit_code == 1
        shown = " ".join(result.output.split())
        assert f"input ceiling of {lowered:,} tokens" in shown
        assert f"below the bundled {BUNDLED[provider]:,}" in shown

    with pytest.raises(ValueError, match="only a local model's can be lowered"):
        run_experiment(
            load(tmp_path, provider),
            tmp_path / "results",
            api_key=KEY,
            transport=httpx2.MockTransport(never),
            catalogue=with_ceiling(provider, lowered),
        )
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("provider", MODELS)
@pytest.mark.parametrize("extra", [0, 1000])
def test_an_equal_or_higher_ceiling_is_accepted_and_shown(
    tmp_path: Path, provider: str, extra: int
) -> None:
    bundled = BUNDLED[provider]
    for command in commands(tmp_path, provider, bundled + extra):
        result = CliRunner().invoke(app, command)
        assert result.exit_code == 0, result.output
        assert (
            f"Input ceiling {bundled + extra:,} tokens per request, bundled card {bundled:,}.\n"
            in result.stdout
        )


def test_a_lowered_local_ceiling_previews_with_a_warning(tmp_path: Path) -> None:
    for command in commands(tmp_path, "local", 200_000):
        result = CliRunner().invoke(app, command)
        assert result.exit_code == 0, result.output
        assert "Input ceiling 200,000 tokens per request, bundled card 1,048,576." in result.stdout
        assert "relies on your server's own context limit" in result.stdout


@pytest.mark.parametrize("provider", ["anthropic", "local"])
def test_a_model_without_a_bundled_card_says_there_is_nothing_to_compare(provider: str) -> None:
    card = PriceCatalogue.load().lookup(provider, MODELS[provider])
    preview = describe_price(card.model_copy(update={"model": "own", "input_ceiling": 9000}))

    assert "Input ceiling 9,000 tokens per request. No bundled card lists this model" in preview


def run_local(tmp_path: Path, ceiling: int, handler: httpx2.MockTransport) -> Path:
    run_experiment(
        load(tmp_path, "local"),
        tmp_path / "results",
        api_key=KEY,
        base_url=BASE,
        transport=handler,
        clock=SkippingClock(),
        catalogue=with_ceiling("local", ceiling),
    )
    return tmp_path / "results" / "deadline"


def test_a_lowered_local_ceiling_runs_and_regrades_with_what_was_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = SkippingClock()

    def wait(request: httpx2.Request) -> httpx2.Response:
        clock.skipped += request.extensions["timeout"]["read"]
        raise httpx2.ReadTimeout("no reply", request=request)

    run_experiment(
        load(tmp_path, "local"),
        tmp_path / "results",
        api_key=KEY,
        base_url=BASE,
        transport=httpx2.MockTransport(wait),
        clock=clock,
        catalogue=with_ceiling("local", 200_000),
    )
    root = tmp_path / "results" / "deadline"
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    assert (plan["input_ceiling"], plan["bundled_input_ceiling"]) == (200_000, 1_048_576)
    for run_id in RUNS:
        ending = RunLog(root, run_id).run_record()
        assert ending is not None and ending.usage.held_tokens == 200_000 + 256

    before = regrade_experiment(root)

    # A later release with another bundled ceiling cannot change a saved experiment.
    def changed(_self: PriceCatalogue, _provider: str, _model: str) -> int:
        return 10**9

    monkeypatch.setattr(PriceCatalogue, "input_ceiling", changed)
    assert regrade_experiment(root) == before
    write_report(root)


def test_a_server_that_ignores_the_lowered_ceiling_stops_the_experiment(tmp_path: Path) -> None:
    body = reply("local")
    body["usage"] = {"prompt_tokens": 200_001, "completion_tokens": 3, "total_tokens": 200_004}
    sent: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return httpx2.Response(200, json=body)

    with pytest.raises(ReservationExceeded):
        run_local(tmp_path, 200_000, httpx2.MockTransport(respond))

    root = tmp_path / "results" / "deadline"
    ending = RunLog(root, RUNS[0]).run_record()
    assert ending is not None
    assert (ending.stop, ending.usage.tokens, ending.usage.held_tokens) == ("error", 200_004, 0)
    assert len(sent) == 1 and not (root / RUNS[1]).exists()


def test_a_scripted_experiment_reserves_nothing_so_its_ceiling_is_not_checked(
    tmp_path: Path,
) -> None:
    path = tmp_path / "experiment.yaml"
    load(tmp_path, "anthropic")
    path.write_text(path.read_text(encoding="utf-8") + "agent: scripted\n", encoding="utf-8")
    command = ["run", str(path), "--pricing", pricing_file("anthropic", 1000)]

    result = CliRunner().invoke(app, command)

    assert result.exit_code == 0, result.output
