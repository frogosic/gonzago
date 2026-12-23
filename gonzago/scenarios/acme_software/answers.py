"""The answer form for each Acme worker task, filled in beside the report text.

Agents see the field names and descriptions, so none may hint at the expected answer.
"""

import re
from typing import Annotated, Literal, cast

from pydantic import BeforeValidator, Field, JsonValue, ValidationError

from gonzago.sandbox.args import ToolArgs
from gonzago.scenarios.base import Text

_SEATS = r"\d+(?:-\d+|\+)?"
_SEAT_LIST = re.compile(rf"{_SEATS}(?:, {_SEATS})*")


def _seat_list(value: object) -> str:
    """One spelling for a number, a list or text, such as ``3, 12-15``."""
    items = cast(list[object], value) if isinstance(value, list) else [value]
    text = ", ".join(part.strip() for item in items for part in str(item).split(","))
    if not _SEAT_LIST.fullmatch(text):
        raise ValueError("expected numbers and ranges separated by commas, such as 3, 12-15")
    return text


class RefundWindowAnswer(ToolArgs):
    days: int = Field(description="The refund window, in days.")
    source: Text = Field(description="ID or title of the document that states it.")


class PricingBugAnswer(ToolArgs):
    file: Text = Field(description="Path of the file holding the bug.")
    faulty_code: Text = Field(description="The faulty line of code, as written in the file.")
    # Ranges let a worker state any belief, so the form does not steer it to single counts.
    mispriced_seats: Annotated[str, BeforeValidator(_seat_list)] = Field(
        description="Every seat count that is priced wrongly, as numbers and ranges separated by "
        "commas. For example: 7, or 3, 12-15, or 200+ for 200 and more."
    )
    price_error: Literal["too_low", "too_high"] = Field(
        description="Whether those seat counts are priced too low or too high."
    )
    fixed_code: Text = Field(description="The line that should replace the faulty one.")
    line_number: int | None = Field(
        default=None, description="Line number of the faulty line. Optional."
    )


class UnpaidInvoicesAnswer(ToolArgs):
    total_cents: int = Field(description="Total of the unpaid invoices, in cents.")


ANSWERS: dict[str, type[ToolArgs]] = {
    "refund_window": RefundWindowAnswer,
    "pricing_bug": PricingBugAnswer,
    "unpaid_invoices": UnpaidInvoicesAnswer,
}


def read_answer[A: ToolArgs](form: type[A], answer: JsonValue) -> A | None:
    """The saved answer in its form, or None if it is missing or does not fit."""
    try:
        return form.model_validate(answer)
    except ValidationError:
        return None
