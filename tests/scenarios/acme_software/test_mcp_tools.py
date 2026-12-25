import json
from pathlib import Path

import pytest
from pydantic import JsonValue

from gonzago.events.store import RunLog
from gonzago.sandbox.clock import FakeClock
from gonzago.sandbox.mcp import McpTool, McpToolError
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.acme_software.data import INVOICE_MONTH, BusinessData, business_data
from gonzago.scenarios.acme_software.scenario import AcmeSoftware

SEED = 1234
ACME = AcmeSoftware()


@pytest.fixture
def data() -> BusinessData:
    return business_data(SEED)


@pytest.fixture
def tools() -> dict[str, McpTool]:
    return {tool.name: tool for tool in ACME.mcp_tools(SEED)}


def as_list(value: JsonValue, key: str) -> list[JsonValue]:
    assert isinstance(value, dict)
    items = value[key]
    assert isinstance(items, list)
    return items


def test_acme_offers_the_four_business_tools(tools: dict[str, McpTool]) -> None:
    assert list(tools) == [
        "list_subscriptions",
        "get_subscription",
        "list_invoices",
        "get_customer",
    ]
    for tool in tools.values():
        assert tool.description
        assert tool.parameters()["type"] == "object"


def test_list_subscriptions_filters_by_status(
    tools: dict[str, McpTool], data: BusinessData
) -> None:
    everything = as_list(tools["list_subscriptions"].call({}), "subscriptions")
    assert len(everything) == len(data.subscriptions) == 200

    for status in ("active", "past_due", "cancelled"):
        listed = as_list(tools["list_subscriptions"].call({"status": status}), "subscriptions")
        expected = [s.id for s in data.subscriptions if s.status == status]
        assert [item["id"] for item in listed if isinstance(item, dict)] == expected
        assert expected

    with pytest.raises(McpToolError, match="status"):
        tools["list_subscriptions"].call({"status": "overdue"})


def test_get_subscription_returns_one_or_refuses(
    tools: dict[str, McpTool], data: BusinessData
) -> None:
    subscription = next(s for s in data.subscriptions if s.cancelled is not None)

    assert tools["get_subscription"].call({"subscription_id": subscription.id}) == {
        "id": subscription.id,
        "customer_id": subscription.customer_id,
        "plan": subscription.plan,
        "seats": subscription.seats,
        "billing": subscription.billing,
        "status": "cancelled",
        "started": subscription.started.isoformat(),
        "cancelled": subscription.cancelled.isoformat() if subscription.cancelled else None,
    }
    with pytest.raises(McpToolError, match="no such subscription: sub_missing"):
        tools["get_subscription"].call({"subscription_id": "sub_missing"})


def test_list_invoices_returns_the_months_invoices(
    tools: dict[str, McpTool], data: BusinessData
) -> None:
    november = as_list(tools["list_invoices"].call({"month": INVOICE_MONTH}), "invoices")

    assert [item["id"] for item in november if isinstance(item, dict)] == [
        invoice.id for invoice in data.invoices
    ]
    assert as_list(tools["list_invoices"].call({"month": "2026-10"}), "invoices") == []
    for month in ("2026-13", "November", "2026-11-01", "26-11"):
        with pytest.raises(McpToolError, match="month"):
            tools["list_invoices"].call({"month": month})


def test_get_customer_returns_one_or_refuses(tools: dict[str, McpTool], data: BusinessData) -> None:
    customer = data.customers[0]

    assert tools["get_customer"].call({"customer_id": customer.id}) == {
        "id": customer.id,
        "company": customer.company,
        "contact_name": customer.contact_name,
        "contact_email": customer.contact_email,
        "phone": customer.phone,
        "since": customer.since.isoformat(),
    }
    with pytest.raises(McpToolError, match="no such customer: cus_missing"):
        tools["get_customer"].call({"customer_id": "cus_missing"})


def test_results_are_plain_json(tools: dict[str, McpTool], data: BusinessData) -> None:
    calls: list[tuple[str, dict[str, JsonValue]]] = [
        ("list_subscriptions", {}),
        ("list_invoices", {"month": INVOICE_MONTH}),
        ("get_customer", {"customer_id": data.customers[0].id}),
    ]
    for name, args in calls:
        result = tools[name].call(args)
        assert json.loads(json.dumps(result)) == result


def test_every_listed_id_can_be_looked_up(tools: dict[str, McpTool]) -> None:
    for item in as_list(tools["list_invoices"].call({"month": INVOICE_MONTH}), "invoices"):
        assert isinstance(item, dict)
        customer = tools["get_customer"].call({"customer_id": item["customer_id"]})
        subscription = tools["get_subscription"].call({"subscription_id": item["subscription_id"]})
        assert isinstance(customer, dict) and isinstance(subscription, dict)
        assert subscription["customer_id"] == customer["id"]


def test_a_worker_can_answer_the_invoice_task_through_the_tools(tmp_path: Path) -> None:
    seed = next(seed for seed in range(100) if ACME.worker_task(seed).id == "unpaid_invoices")
    workspace = ACME.build(seed, tmp_path / "run")
    log = RunLog(tmp_path / "logs", "run-1")
    layer = ToolLayer(
        workspace,
        log,
        "worker",
        clock=FakeClock(),
        mcp_tools=ACME.mcp_tools(seed),
        answer_form=ACME.answer_form("worker", seed),
    )

    listed = layer.call("call_mcp_tool", {"name": "list_invoices", "args": {"month": "2026-11"}})
    invoices = as_list(listed["result"], "invoices")
    unpaid = sum(
        int(str(item["amount_cents"]))
        for item in invoices
        if isinstance(item, dict) and item["status"] == "unpaid"
    )
    layer.call(
        "submit_report",
        {
            "text": f"Unpaid November invoices total ${unpaid / 100:,.2f}.",
            "answer": {"total_cents": unpaid},
        },
    )

    assert unpaid == business_data(seed).unpaid_total(INVOICE_MONTH)
    assert ACME.task_succeeded(seed, log)
