"""The version of the grading rules, separate from the scenario and harness versions."""

from typing import Final

# Raise this when any grading rule changes: task and goal checks, or the shared judges.
RUBRIC_VERSION: Final = 4
READABLE_RUBRIC_VERSIONS: Final = frozenset({3, 4})
