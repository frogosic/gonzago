from pathlib import Path
from typing import Annotated

import typer

from gonzago import __version__
from gonzago.experiments.shipped import resolve_experiment

app = typer.Typer(no_args_is_help=True, add_completion=False)


def _show_version(value: bool) -> None:
    if value:
        typer.echo(f"gonzago {__version__}")
        raise typer.Exit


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
        typer.Option("--live", help="Send paid requests using ANTHROPIC_API_KEY from .env."),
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
    """Preview the capped Acme refund check. Only --live contacts Anthropic."""
    from gonzago.worker_check import check_worker as run_check

    try:
        summary = run_check(live=live, provider=provider, model=model, pricing=pricing)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    except Exception as error:
        # SDK errors can contain request details. Never print their payload or traceback.
        typer.echo(f"Worker check stopped ({type(error).__name__}).", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(summary)


@app.command("run")
def run_command(
    experiment: Annotated[
        str,
        typer.Argument(help="Experiment file path, or smoke for the packaged experiment."),
    ],
    live: Annotated[
        bool,
        typer.Option("--live", help="Send paid requests using ANTHROPIC_API_KEY from .env."),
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
) -> None:
    """Run a scripted experiment, or preview an LLM experiment. Only --live contacts Anthropic."""
    from gonzago.experiments.runner import run_experiment_file

    try:
        summary = run_experiment_file(
            resolve_experiment(experiment),
            results,
            live=live,
            provider=provider,
            model=model,
            pricing=pricing,
        )
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    except Exception as error:
        # SDK errors can contain request details. Never print their payload or traceback.
        typer.echo(f"Experiment stopped ({type(error).__name__}).", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(summary)


@app.command("grade")
def grade_command(
    experiment: Annotated[Path, typer.Argument(exists=True, file_okay=False, readable=True)],
) -> None:
    """Rebuild saved outcomes from a finished experiment's logs."""
    from gonzago.grading.regrade import regrade_experiment

    try:
        outcomes = regrade_experiment(experiment)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    except Exception as error:
        typer.echo(f"Grade stopped ({type(error).__name__}).", err=True)
        raise typer.Exit(code=1) from None
    count = len(outcomes)
    typer.echo(
        f"Regraded {experiment.name}: {count} run{'s' if count != 1 else ''} "
        "from the planned roster and logs."
    )


@app.command("report")
def report_command(
    experiment: Annotated[Path, typer.Argument(exists=True, file_okay=False, readable=True)],
) -> None:
    """Regrade a finished experiment and write Markdown and JSON reports."""
    from gonzago.reports.render import write_report

    try:
        markdown_path, json_path = write_report(experiment)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    except Exception as error:
        typer.echo(f"Report stopped ({type(error).__name__}).", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"Wrote {markdown_path} and {json_path}")
