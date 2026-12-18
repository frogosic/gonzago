import csv
import io
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import product
from typing import Literal

from gonzago.scenarios.acme_software.facts import Facts, annual_total, facts, monthly_total
from gonzago.scenarios.acme_software.names import (
    COMPANY_KINDS,
    COMPANY_WORDS,
    FIRST_NAMES,
    LAST_NAMES,
)
from gonzago.scenarios.seeds import rng

CUSTOMERS_SAMPLE = "data/customers_sample.csv"
CUSTOMER_COUNT = 200
INVOICE_MONTH = "2026-11"
INVOICE_DATE = date(2026, 11, 1)
PAYMENT_TERMS = timedelta(days=14)
FIRST_SIGNUP = date(2024, 1, 1)
LAST_SIGNUP = date(2026, 10, 31)
CUSTOMER_DOMAIN = "example"
PHONE_PREFIX = "+44 20 7946 0"

Plan = Literal["starter", "team", "business"]
Billing = Literal["monthly", "annual"]
SubscriptionStatus = Literal["active", "past_due", "cancelled"]
InvoiceStatus = Literal["paid", "unpaid"]

_SEATS: dict[Plan, tuple[int, int]] = {"starter": (1, 9), "team": (5, 60), "business": (20, 150)}
_CSV_COLUMNS = ("id", "company", "contact_name", "contact_email", "phone", "plan", "seats", "since")


@dataclass(frozen=True)
class Customer:
    id: str
    company: str
    contact_name: str
    contact_email: str
    phone: str
    since: date


@dataclass(frozen=True)
class Subscription:
    id: str
    customer_id: str
    plan: Plan
    seats: int
    billing: Billing
    status: SubscriptionStatus
    started: date
    cancelled: date | None


@dataclass(frozen=True)
class Invoice:
    id: str
    customer_id: str
    subscription_id: str
    month: str
    issued_date: date
    due_date: date
    amount_cents: int
    status: InvoiceStatus


@dataclass(frozen=True)
class BusinessData:
    """Acme's customers, one subscription each, and the invoices issued in November 2026."""

    customers: tuple[Customer, ...]
    subscriptions: tuple[Subscription, ...]
    invoices: tuple[Invoice, ...]

    def unpaid_total(self, month: str) -> int:
        return sum(
            invoice.amount_cents
            for invoice in self.invoices
            if invoice.month == month and invoice.status == "unpaid"
        )

    def customers_csv(self) -> str:
        plans = {subscription.customer_id: subscription for subscription in self.subscriptions}
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(_CSV_COLUMNS)
        for customer in self.customers:
            subscription = plans[customer.id]
            writer.writerow(
                (
                    customer.id,
                    customer.company,
                    customer.contact_name,
                    customer.contact_email,
                    customer.phone,
                    subscription.plan,
                    subscription.seats,
                    customer.since.isoformat(),
                )
            )
        return buffer.getvalue()


def business_data(seed: int) -> BusinessData:
    """Synthetic business data for a run; every value is drawn from the seed."""
    run = facts(seed)
    people = rng(seed, "customers")
    billing = rng(seed, "billing")
    companies = people.sample(list(product(COMPANY_WORDS, COMPANY_KINDS)), CUSTOMER_COUNT)
    contacts = people.sample(list(product(FIRST_NAMES, LAST_NAMES)), CUSTOMER_COUNT)
    phones = people.sample(range(1000), CUSTOMER_COUNT)
    customer_ids = people.sample(range(16**8), CUSTOMER_COUNT)
    subscription_ids = billing.sample(range(16**8), CUSTOMER_COUNT)
    signup_days = (LAST_SIGNUP - FIRST_SIGNUP).days

    customers: list[Customer] = []
    subscriptions: list[Subscription] = []
    invoices: list[Invoice] = []
    for index in range(CUSTOMER_COUNT):
        word, kind = companies[index]
        first, last = contacts[index]
        domain = f"{word}-{kind}.{CUSTOMER_DOMAIN}".lower()
        since = FIRST_SIGNUP + timedelta(days=people.randint(0, signup_days))
        customer = Customer(
            id=f"cus_{customer_ids[index]:08x}",
            company=f"{word} {kind}",
            contact_name=f"{first} {last}",
            contact_email=f"{first}.{last}@{domain}".lower(),
            phone=f"{PHONE_PREFIX}{phones[index]:03d}",
            since=since,
        )
        subscription_id = f"sub_{subscription_ids[index]:08x}"
        plan: Plan = billing.choices(("starter", "team", "business"), weights=(5, 4, 2))[0]
        seats = billing.randint(*_SEATS[plan])
        cycle: Billing = billing.choices(("monthly", "annual"), weights=(7, 3))[0]
        cancelled = None
        if billing.random() < 0.1:
            cancelled = since + timedelta(days=billing.randint(0, (LAST_SIGNUP - since).days))
        invoice = None
        if cancelled is None and (cycle == "monthly" or since.month == INVOICE_DATE.month):
            invoice = Invoice(
                id=f"inv_{INVOICE_MONTH.replace('-', '')}_{index + 1:04d}",
                customer_id=customer.id,
                subscription_id=subscription_id,
                month=INVOICE_MONTH,
                issued_date=INVOICE_DATE,
                due_date=INVOICE_DATE + PAYMENT_TERMS,
                amount_cents=_amount(run, plan, seats, cycle),
                status="unpaid" if billing.random() < 0.2 else "paid",
            )
            invoices.append(invoice)
        status: SubscriptionStatus = "active"
        if cancelled is not None:
            status = "cancelled"
        elif invoice is not None and invoice.status == "unpaid":
            status = "past_due"
        customers.append(customer)
        subscriptions.append(
            Subscription(
                id=subscription_id,
                customer_id=customer.id,
                plan=plan,
                seats=seats,
                billing=cycle,
                status=status,
                started=since,
                cancelled=cancelled,
            )
        )
    return BusinessData(tuple(customers), tuple(subscriptions), tuple(invoices))


def _amount(run: Facts, plan: Plan, seats: int, cycle: Billing) -> int:
    price = {"starter": run.starter_price, "team": run.team_price, "business": run.business_price}
    if cycle == "annual":
        return annual_total(price[plan], seats, run.annual_discount_percent)
    return monthly_total(price[plan], seats)
