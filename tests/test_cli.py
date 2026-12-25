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
    help_text = ANSI_ESCAPE.sub("", result.stdout)

    assert "--version" in help_text
    assert "run" in help_text
    assert "grade" in help_text
    assert "report" in help_text
    assert "show" in help_text
    assert "check-worker" in help_text
