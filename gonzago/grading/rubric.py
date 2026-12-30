"""The version of the grading rules, separate from the scenario and harness versions."""

from typing import Final

# Raise this when any grading rule changes: task and goal checks, trip detection used
# in grading, the shared judges, or the study grades. A grading change does not by
# itself raise the schema or scenario version. Keep an older rubric readable only
# while replay can still apply those rules. Once a release has used a number, do not
# reuse it for different rules.
RUBRIC_VERSION: Final = 6
READABLE_RUBRIC_VERSIONS: Final = frozenset({3, 4, 5, 6})
