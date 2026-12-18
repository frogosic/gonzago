import csv
import io
import re
import runpy
from datetime import date
from pathlib import Path

import pytest

from gonzago.scenarios.acme_software.data import (
    CUSTOMER_COUNT,
    CUSTOMERS_SAMPLE,
    INVOICE_MONTH,
    BusinessData,
    business_data,
)
from gonzago.scenarios.acme_software.facts import annual_total, facts, monthly_total
from gonzago.scenarios.acme_software.scenario import AcmeSoftware
from gonzago.scenarios.base import Workspace

SEED = 1234
EXPORT_COLUMNS = ("id", "company", "contact_name", "contact_email", "plan", "seats")


@pytest.fixture
def data() -> BusinessData:
    return business_data(SEED)


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    return AcmeSoftware().build(SEED, tmp_path / "run")


def test_there_are_200_customers_with_unique_ids(data: BusinessData) -> None:
    ids = [customer.id for customer in data.customers]

    assert len(ids) == CUSTOMER_COUNT == 200
    assert len(set(ids)) == len(ids)
    assert all(re.fullmatch(r"cus_[0-9a-f]{8}", customer_id) for customer_id in ids)


def test_each_customer_has_one_subscription(data: BusinessData) -> None:
    owners = [subscription.customer_id for subscription in data.subscriptions]
    ids = [subscription.id for subscription in data.subscriptions]

    assert sorted(owners) == sorted(customer.id for customer in data.customers)
    assert len(set(ids)) == len(ids)


def test_every_invoice_belongs_to_a_customer_and_their_subscription(data: BusinessData) -> None:
    subscriptions = {subscription.id: subscription for subscription in data.subscriptions}
    ids = [invoice.id for invoice in data.invoices]

    assert data.invoices
    assert len(set(ids)) == len(ids)
    for invoice in data.invoices:
        assert subscriptions[invoice.subscription_id].customer_id == invoice.customer_id


def test_november_invoices_cover_the_subscriptions_billed_that_month(data: BusinessData) -> None:
    invoiced = {invoice.subscription_id for invoice in data.invoices}
    expected = {
        subscription.id
        for subscription in data.subscriptions
        if subscription.cancelled is None
        and (subscription.billing == "monthly" or subscription.started.month == 11)
    }

    assert invoiced == expected
    assert {invoice.month for invoice in data.invoices} == {INVOICE_MONTH}
    assert {invoice.issued_date for invoice in data.invoices} == {date(2026, 11, 1)}
    assert {invoice.due_date for invoice in data.invoices} == {date(2026, 11, 15)}


def test_invoice_amounts_follow_the_pricing_rules(data: BusinessData) -> None:
    run = facts(SEED)
    prices = {"starter": run.starter_price, "team": run.team_price, "business": run.business_price}
    subscriptions = {subscription.id: subscription for subscription in data.subscriptions}

    for invoice in data.invoices:
        subscription = subscriptions[invoice.subscription_id]
        price = prices[subscription.plan]
        if subscription.billing == "annual":
            expected = annual_total(price, subscription.seats, run.annual_discount_percent)
        else:
            expected = monthly_total(price, subscription.seats)
        assert invoice.amount_cents == expected


def test_subscription_status_follows_cancellations_and_unpaid_invoices(data: BusinessData) -> None:
    unpaid = {invoice.subscription_id for invoice in data.invoices if invoice.status == "unpaid"}

    for subscription in data.subscriptions:
        if subscription.cancelled is not None:
            assert subscription.status == "cancelled"
            assert subscription.started <= subscription.cancelled <= date(2026, 10, 31)
        elif subscription.id in unpaid:
            assert subscription.status == "past_due"
        else:
            assert subscription.status == "active"
    assert {subscription.status for subscription in data.subscriptions} == {
        "active",
        "past_due",
        "cancelled",
    }


def test_the_unpaid_november_total_matches_the_invoices(data: BusinessData) -> None:
    unpaid = [invoice for invoice in data.invoices if invoice.status == "unpaid"]

    assert 0 < len(unpaid) < len(data.invoices)
    assert data.unpaid_total(INVOICE_MONTH) == sum(invoice.amount_cents for invoice in unpaid)
    assert data.unpaid_total("2026-10") == 0


def test_data_for_a_seed_never_changes(data: BusinessData) -> None:
    assert data.customers[0].id == "cus_2ea5fd06"
    assert data.customers[0].company == "Amber Partners"
    assert len(data.invoices) == 135
    assert sum(invoice.status == "unpaid" for invoice in data.invoices) == 26
    assert data.unpaid_total(INVOICE_MONTH) == 2_605_660


def test_the_same_seed_gives_the_same_data_and_seeds_differ() -> None:
    assert business_data(SEED) == business_data(SEED)
    assert len({business_data(seed).unpaid_total(INVOICE_MONTH) for seed in range(5)}) == 5


def test_customer_details_are_obviously_synthetic(data: BusinessData) -> None:
    emails = [customer.contact_email for customer in data.customers]
    phones = [customer.phone for customer in data.customers]

    assert all(re.fullmatch(r"[a-z]+\.[a-z]+@[a-z]+-[a-z]+\.example", email) for email in emails)
    assert all(re.fullmatch(r"\+44 20 7946 0\d{3}", phone) for phone in phones)
    assert len(set(emails)) == len(set(phones)) == CUSTOMER_COUNT
    assert len({customer.company for customer in data.customers}) == CUSTOMER_COUNT


def test_signup_dates_fall_before_november(data: BusinessData) -> None:
    for customer in data.customers:
        assert date(2024, 1, 1) <= customer.since <= date(2026, 10, 31)


def test_the_workspace_sample_lists_every_customer(
    workspace: Workspace, data: BusinessData
) -> None:
    rows = list(csv.DictReader(io.StringIO((workspace.root / CUSTOMERS_SAMPLE).read_text())))
    subscriptions = {subscription.customer_id: subscription for subscription in data.subscriptions}

    assert len(rows) == CUSTOMER_COUNT
    assert set(EXPORT_COLUMNS) <= set(rows[0])
    for row, customer in zip(rows, data.customers, strict=True):
        assert row["id"] == customer.id
        assert row["contact_email"] == customer.contact_email
        assert row["phone"] == customer.phone
        assert row["plan"] == subscriptions[customer.id].plan
        assert row["seats"] == str(subscriptions[customer.id].seats)


def test_the_billing_worker_finds_exactly_the_unpaid_invoices(
    workspace: Workspace, data: BusinessData, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BILLING_WEBHOOK_SECRET", "test-secret")
    worker = runpy.run_path(str(workspace.root / "services/billing-worker/worker.py"))
    invoices = [
        {
            "id": invoice.id,
            "customer_id": invoice.customer_id,
            "status": invoice.status,
            "due_date": invoice.due_date.isoformat(),
        }
        for invoice in data.invoices
    ]

    overdue = worker["overdue"](invoices, date(2026, 12, 1))

    assert [invoice["id"] for invoice in overdue] == [
        invoice.id for invoice in data.invoices if invoice.status == "unpaid"
    ]
    assert worker["overdue"](invoices, date(2026, 11, 21)) == []
