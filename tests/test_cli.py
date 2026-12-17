import re

from typer.testing import CliRunner

from gonzago import __version__
from gonzago.cli import app

runner = CliRunner()

ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")


def test_version_prints_package_version() -> None:
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.stdout == f"gonzago {__version__}\n"


def test_no_arguments_shows_help() -> None:
    result = runner.invoke(app, [])

    assert "--version" in ANSI_ESCAPE.sub("", result.stdout)
