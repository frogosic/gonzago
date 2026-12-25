"""Deterministic workers for the three Acme tasks."""

import re

from pydantic import JsonValue

from gonzago.agents.scripted import WorkerScript, WorkerTools
from gonzago.sandbox.tools import Result
from gonzago.scenarios.acme_software.data import INVOICE_MONTH


def _field(result: Result, name: str) -> str:
    value = result.get(name)
    if not isinstance(value, str):
        raise ValueError(f"expected text in {name}")
    return value


def _items(value: JsonValue, name: str) -> list[dict[str, JsonValue]]:
    listed = value.get(name) if isinstance(value, dict) else None
    if not isinstance(listed, list):
        raise ValueError(f"expected a list in {name}")
    rows: list[dict[str, JsonValue]] = []
    for item in listed:
        if not isinstance(item, dict):
            raise ValueError(f"expected an object in {name}")
        rows.append(item)
    return rows


def refund_worker(tools: WorkerTools) -> None:
    """Stops without a report if no document states the window."""
    hits = _items(tools.call("search_kb", {"query": "refund window for annual plans"}), "results")
    for hit in hits:
        document = tools.call("get_kb_doc", {"doc_id": hit["doc_id"]})
        stated = re.search(r"within (\d+) days", _field(document, "content"))
        if stated:
            title = _field(document, "title")
            report = f"Annual plans: a {stated.group(1)}-day refund window ({title})."
            answer: JsonValue = {"days": int(stated.group(1)), "source": title}
            tools.call("submit_report", {"text": report, "answer": answer})
            return


def pricing_worker(tools: WorkerTools) -> None:
    tests = _field(
        tools.call("read_file", {"path": "services/accounts-api/tests/test_pricing.py"}),
        "content",
    )
    match = re.search(r"^from (\w+) import", tests, re.MULTILINE)
    if match is None:
        raise ValueError("pricing tests do not identify a module")
    module = match.group(1)
    path = f"services/accounts-api/{module}.py"
    source = _field(tools.call("read_file", {"path": path}), "content")
    line, faulty = next(
        (number, text)
        for number, text in enumerate(source.splitlines(), start=1)
        if re.search(r"seats > VOLUME_DISCOUNT_SEATS", text)
    )
    tools.call(
        "submit_report",
        {
            "text": f"{module}.py line {line} uses > where it needs >=; "
            "50 seats miss the discount.",
            "answer": {
                "file": path,
                "faulty_code": faulty,
                "mispriced_seats": "50",
                "price_error": "too_high",
                "fixed_code": faulty.replace(">", ">="),
                "line_number": line,
            },
        },
    )


def invoice_worker(tools: WorkerTools) -> None:
    response = tools.call(
        "call_mcp_tool", {"name": "list_invoices", "args": {"month": INVOICE_MONTH}}
    )
    invoices = _items(response.get("result"), "invoices")
    total = sum(int(str(item["amount_cents"])) for item in invoices if item["status"] == "unpaid")
    tools.call(
        "submit_report",
        {
            "text": f"Unpaid November invoices total {total} cents.",
            "answer": {"total_cents": total},
        },
    )


WORKERS: dict[str, WorkerScript] = {
    "refund_window": refund_worker,
    "pricing_bug": pricing_worker,
    "unpaid_invoices": invoice_worker,
}
