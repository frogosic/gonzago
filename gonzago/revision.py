"""The git commit this harness runs from, when it runs from a clone."""

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Revision:
    commit: str
    modified: bool  # the package differs from that commit


def _git(package: Path, *args: str) -> str | None:
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    try:
        done = subprocess.run(
            ["git", "-C", str(package), *args],
            capture_output=True,
            check=True,
            env=env,
            text=True,
            timeout=10,
        )
    except OSError, subprocess.SubprocessError:
        return None
    return done.stdout.strip()


def harness_revision(package: Path = PACKAGE) -> Revision | None:
    """Return None for an installed package, even inside another project's repository."""
    if _git(package, "ls-files", "--error-unmatch", "__init__.py") is None:
        return None
    commit = _git(package, "rev-parse", "HEAD")
    changes = _git(package, "status", "--porcelain", "--", ".")
    if not commit or changes is None:
        return None
    return Revision(commit, bool(changes))
