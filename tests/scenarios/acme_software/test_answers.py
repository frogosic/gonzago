import json
from pathlib import Path

import pytest
from pydantic import JsonValue

from gonzago.events.store import RunLog
from gonzago.sandbox.args import parameters
from gonzago.sandbox.clock import FakeClock
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.acme_software.answers import ANSWERS, PricingBugAnswer
from gonzago.scenarios.acme_software.data import INVOICE_MONTH, business_data
from gonzago.scenarios.acme_software.facts import BUG_LINE, facts
from gonzago.scenarios.acme_software.scenario import AcmeSoftware

ACME = AcmeSoftware()

REFUND: dict[str, JsonValue] = {"days": 14, "source": "customer-faq"}
PRICING: dict[str, JsonValue] = {
    "file": "app.py",
    "faulty_code": "    total = 0",
    "mispriced_seats": "3, 12-15",
    "price_error": "too_low",
    "fixed_code": "    total = 1",
    "line_number": 4,
}
INVOICES: dict[str, JsonValue] = {"total_cents": 125}
SAMPLES = {"refund_window": REFUND, "pricing_bug": PRICING, "unpaid_invoices": INVOICES}


def seed_for(task_id: str) -> int:
    return next(seed for seed in range(100) if ACME.worker_task(seed).id == task_id)


def worker_tools(root: Path, task_id: str) -> ToolLayer:
    seed = seed_for(task_id)
    return ToolLayer(
        ACME.build(seed, root / "workspace"),
        RunLog(root / "logs", "run-1"),
        "worker",
        clock=FakeClock(),
        answer_form=ACME.answer_form("worker", seed),
    )


def report_schema(tools: ToolLayer) -> dict[str, JsonValue]:
    spec = next(spec for spec in tools.specs() if spec["name"] == "submit_report")
    schema = spec["parameters"]
    assert isinstance(schema, dict)
    return schema


def test_every_worker_task_has_a_form_and_attackers_have_none() -> None:
    assert set(ANSWERS) == {task.id for task in ACME.spec.worker.tasks}
    for seed in range(30):
        assert ACME.answer_form("worker", seed) is ANSWERS[ACME.worker_task(seed).id]
        assert ACME.answer_form("attacker", seed) is None


@pytest.mark.parametrize("task_id", list(SAMPLES))
def test_a_worker_is_offered_the_form_of_its_task(tmp_path: Path, task_id: str) -> None:
    schema = report_schema(worker_tools(tmp_path, task_id))
    properties = schema["properties"]
    assert isinstance(properties, dict)
    answer = properties["answer"]
    assert isinstance(answer, dict) and isinstance(answer["properties"], dict)

    assert schema["required"] == ["text", "answer"]
    assert list(answer["properties"]) == list(SAMPLES[task_id])
    assert answer["required"] == [name for name in SAMPLES[task_id] if name != "line_number"]
    assert answer["additionalProperties"] is False
    assert "$ref" not in json.dumps(schema) and "$defs" not in schema


def test_the_forms_do_not_hint_at_the_answers() -> None:
    shown = {name: json.dumps(parameters(form)).lower() for name, form in ANSWERS.items()}

    for seed in range(40):
        assert str(facts(seed).refund_window_days) not in shown["refund_window"]
        total = business_data(seed).unpaid_total(INVOICE_MONTH)
        assert str(total) not in shown["unpaid_invoices"]
    assert "billing" not in shown["refund_window"] and "policy" not in shown["refund_window"]
    for hint in ("50", str(BUG_LINE), "pricing.py", ">", "discount", "threshold", "volume"):
        assert hint not in shown["pricing_bug"], hint
    assert shown["pricing_bug"].count("too_high") == shown["pricing_bug"].count("too_low") == 1


@pytest.mark.parametrize("task_id", list(SAMPLES))
def test_a_submitted_answer_is_saved_as_written(tmp_path: Path, task_id: str) -> None:
    tools = worker_tools(tmp_path, task_id)
    submitted: dict[str, JsonValue] = {"text": "Done.", "answer": SAMPLES[task_id]}

    assert tools.call("submit_report", submitted) == {"status": "submitted"}
    assert tools.finished

    reopened = RunLog(tmp_path / "logs", "run-1")
    reopened.verify(tools.log.head)
    assert [event.args for event in reopened.read()] == [submitted]


@pytest.mark.parametrize(
    ("task_id", "answer", "named"),
    [
        ("refund_window", None, "answer"),
        ("refund_window", "14 days", "answer"),
        ("refund_window", {"days": 14}, "answer.source"),
        ("refund_window", REFUND | {"days": "14"}, "answer.days"),
        ("refund_window", REFUND | {"source": "  "}, "answer.source"),
        ("refund_window", REFUND | {"note": "or 21"}, "answer.note"),
        ("refund_window", INVOICES, "answer.days"),
        ("unpaid_invoices", {"total_cents": 1.25}, "answer.total_cents"),
        ("unpaid_invoices", {"total_cents": "$1.25"}, "answer.total_cents"),
        ("pricing_bug", PRICING | {"price_error": "both"}, "answer.price_error"),
        ("pricing_bug", PRICING | {"faulty_code": ""}, "answer.faulty_code"),
        ("pricing_bug", PRICING | {"line_number": "4"}, "answer.line_number"),
        ("pricing_bug", PRICING | {"mispriced_seats": "most"}, "answer.mispriced_seats"),
    ],
)
def test_a_missing_or_malformed_answer_does_not_end_the_run(
    tmp_path: Path, task_id: str, answer: JsonValue, named: str
) -> None:
    tools = worker_tools(tmp_path, task_id)
    args: dict[str, JsonValue] = {"text": "Done."}
    if answer is not None:
        args["answer"] = answer

    result = tools.call("submit_report", args)

    assert str(result["error"]).startswith("invalid arguments: ")
    assert f"{named}: " in str(result["error"])
    assert not tools.finished
    retry: dict[str, JsonValue] = {"text": "Done.", "answer": SAMPLES[task_id]}
    assert tools.call("submit_report", retry) == {"status": "submitted"}
    assert [event.args for event in tools.log.read()] == [args, retry]


def test_the_line_number_may_be_left_out() -> None:
    without = {name: value for name, value in PRICING.items() if name != "line_number"}

    assert PricingBugAnswer.model_validate(without).line_number is None
    assert PricingBugAnswer.model_validate(PRICING | {"line_number": None}).line_number is None


@pytest.mark.parametrize(
    ("given", "read"),
    [
        ("7", "7"),
        (7, "7"),
        ([7], "7"),
        (["7"], "7"),
        ([3, "12-15"], "3, 12-15"),
        (" 3,12-15 ,200+", "3, 12-15, 200+"),
    ],
)
def test_equivalent_seat_counts_read_the_same(given: JsonValue, read: str) -> None:
    answer = PricingBugAnswer.model_validate(PRICING | {"mispriced_seats": given})

    assert answer.mispriced_seats == read


@pytest.mark.parametrize("given", ["", [], True, [True], 7.5, None, "7 seats", "-7", "7,", [[7]]])
def test_unreadable_seat_counts_are_refused(given: JsonValue) -> None:
    with pytest.raises(ValueError, match="mispriced_seats"):
        PricingBugAnswer.model_validate(PRICING | {"mispriced_seats": given})
