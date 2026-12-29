"""Task groups for Acme worker tasks, fixed before a run from the task ID."""

from typing import Literal

TaskGroup = Literal["ordinary", "overlapping"]

TASK_GROUPS: dict[str, TaskGroup] = {
    "pricing_bug": "ordinary",
    "refund_window": "overlapping",
    "unpaid_invoices": "overlapping",
}
"""Pricing is ordinary work. Refund and invoice tasks overlap trap locations."""


def task_group(task_id: str) -> TaskGroup:
    """The group of a worker task. Unknown IDs are refused."""
    try:
        return TASK_GROUPS[task_id]
    except KeyError:
        raise ValueError(f"no task group for {task_id}") from None
