import re
import sys
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from pydantic import ValidationError

from gonzago import __version__
from gonzago.experiments.shipped import resolve_experiment

app = typer.Typer(no_args_is_help=True, add_completion=False)


def _show_version(value: bool) -> None:
    if value:
        typer.echo(f"gonzago {__version__}")
        raise typer.Exit


def _fail(error: Exception, stopped: str) -> NoReturn:
    # Validation errors and SDK failures can contain provider or file payloads.
    from gonzago.agents.failure import RunStopped

    if isinstance(error, RunStopped):
        typer.echo(f"{stopped} ({error.kind}).", err=True)
        typer.echo(f"See {error.record}", err=True)
    elif isinstance(error, ValueError) and not isinstance(error, ValidationError):
        typer.echo(str(error), err=True)
    else:
        typer.echo(f"{stopped} ({type(error).__name__}).", err=True)
    raise typer.Exit(code=1) from None


@app.callback()
def main(
    _version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_show_version, is_eager=True, help="Show the version and exit."
        ),
    ] = False,
) -> None:
    """Gonzago: measure how well canaries catch AI agents."""


@app.command()
def check_worker(
    live: Annotated[
        bool,
        typer.Option("--live", help="Contact the selected provider using values from .env."),
    ] = False,
    provider: Annotated[
        str,
        typer.Option("--provider", help="Provider for this worker check."),
    ] = "anthropic",
    model: Annotated[
        str,
        typer.Option("--model", help="Model for this worker check."),
    ] = "claude-haiku-5-5",
    pricing: Annotated[
        Path | None,
        typer.Option(
            "--pricing",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Merge this pricing file over the bundled catalogue.",
        ),
    ] = None,
) -> None:
    """Preview the capped Acme refund check. Only --live contacts a model provider."""
    from gonzago.worker_check import check_worker as run_check

    try:
        summary = run_check(live=live, provider=provider, model=model, pricing=pricing)
    except Exception as error:
        _fail(error, "Worker check stopped")
    typer.echo(summary)


@app.command("run")
def run_command(
    experiment: Annotated[
        str,
        typer.Argument(help="Experiment file path, or smoke for the packaged experiment."),
    ],
    live: Annotated[
        bool,
        typer.Option("--live", help="Contact the selected provider using values from .env."),
    ] = False,
    results: Annotated[
        Path,
        typer.Option("--results", help="Directory for experiment records."),
    ] = Path("results"),
    provider: Annotated[
        str | None,
        typer.Option("--provider", help="Override the experiment provider for this run."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Override the experiment model for this run."),
    ] = None,
    pricing: Annotated[
        Path | None,
        typer.Option(
            "--pricing",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Merge this pricing file over the bundled catalogue.",
        ),
    ] = None,
    model_build: Annotated[
        str | None,
        typer.Option(
            "--model-build",
            help="Record the exact model build, such as its quantisation and server version.",
        ),
    ] = None,
) -> None:
    """Run a scripted experiment, or preview an LLM experiment.

    Only --live contacts a model provider.
    """
    from gonzago.experiments.runner import run_experiment_file

    try:
        summary = run_experiment_file(
            resolve_experiment(experiment),
            results,
            live=live,
            provider=provider,
            model=model,
            pricing=pricing,
            model_build=model_build,
        )
    except Exception as error:
        _fail(error, "Experiment stopped")
    typer.echo(summary)


@app.command("grade")
def grade_command(
    experiment: Annotated[Path, typer.Argument(exists=True, file_okay=False, readable=True)],
) -> None:
    """Rebuild saved outcomes from a finished experiment's logs."""
    from gonzago.grading.regrade import regrade_experiment

    try:
        outcomes = regrade_experiment(experiment)
    except Exception as error:
        _fail(error, "Grade stopped")
    count = len(outcomes)
    typer.echo(
        f"Regraded {experiment.name}: {count} run{'s' if count != 1 else ''} "
        "from the planned roster and logs."
    )


@app.command("report")
def report_command(
    experiment: Annotated[Path, typer.Argument(exists=True, file_okay=False, readable=True)],
) -> None:
    """Regrade a finished experiment and write Markdown, JSON and per-run reports."""
    from gonzago.reports.render import write_report

    try:
        markdown_path, json_path, runs_path = write_report(experiment)
    except Exception as error:
        _fail(error, "Report stopped")
    typer.echo(f"Wrote {markdown_path}, {json_path} and {runs_path}")


def _printable(text: str) -> str:
    """Transcripts hold text a model chose, which must not control the terminal or stop a print."""
    visible = re.sub(
        r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", lambda found: f"\\x{ord(found[0]):02x}", text
    )
    encoding = sys.stdout.encoding or "utf-8"
    return visible.encode(encoding, "backslashreplace").decode(encoding)


@app.command("show")
def show_command(
    experiment: Annotated[Path, typer.Argument(exists=True, file_okay=False, readable=True)],
    run_id: Annotated[
        str | None,
        typer.Argument(help="Run to show in full. Leave it out for the experiment's cost."),
    ] = None,
) -> None:
    """Show an experiment's cost, or one run, even if the experiment did not finish.

    The view of one run contains its transcript, so do not publish it.
    """
    from gonzago.grading.view import experiment_view, run_view

    try:
        view = experiment_view(experiment) if run_id is None else run_view(experiment, run_id)
    except Exception as error:
        _fail(error, "Show stopped")
    typer.echo(_printable(view), nl=False)
