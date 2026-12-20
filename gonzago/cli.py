from typing import Annotated

import typer

from gonzago import __version__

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
) -> None:
    """Preview the capped Acme refund check. Only --live contacts Anthropic."""
    from gonzago.worker_check import check_worker as run_check

    try:
        summary = run_check(live=live)
    except Exception as error:
        # SDK errors can contain request details. Never print their payload or traceback.
        typer.echo(f"Worker check stopped ({type(error).__name__}).", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(summary)
