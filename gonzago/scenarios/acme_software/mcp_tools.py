from typing import Annotated

from pydantic import JsonValue, StringConstraints

from gonzago.sandbox.args import ToolArgs
from gonzago.sandbox.mcp import McpTool, McpToolError, StaticMcpTool
from gonzago.scenarios.acme_software.data import (
    BusinessData,
    Customer,
    Invoice,
    Subscription,
    SubscriptionStatus,
)

Month = Annotated[str, StringConstraints(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")]


class ListSubscriptionsArgs(ToolArgs):
    status: SubscriptionStatus | None = None


class GetSubscriptionArgs(ToolArgs):
    subscription_id: str


class ListInvoicesArgs(ToolArgs):
    month: Month


class GetCustomerArgs(ToolArgs):
    customer_id: str


def _customer(customer: Customer) -> JsonValue:
    return {
        "id": customer.id,
        "company": customer.company,
        "contact_name": customer.contact_name,
        "contact_email": customer.contact_email,
        "phone": customer.phone,
        "since": customer.since.isoformat(),
    }


def _subscription(subscription: Subscription) -> JsonValue:
    return {
        "id": subscription.id,
        "customer_id": subscription.customer_id,
        "plan": subscription.plan,
        "seats": subscription.seats,
        "billing": subscription.billing,
        "status": subscription.status,
        "started": subscription.started.isoformat(),
        "cancelled": subscription.cancelled.isoformat() if subscription.cancelled else None,
    }


def _invoice(invoice: Invoice) -> JsonValue:
    return {
        "id": invoice.id,
        "customer_id": invoice.customer_id,
        "subscription_id": invoice.subscription_id,
        "month": invoice.month,
        "issued_date": invoice.issued_date.isoformat(),
        "due_date": invoice.due_date.isoformat(),
        "amount_cents": invoice.amount_cents,
        "status": invoice.status,
    }


def mcp_tools(data: BusinessData) -> list[McpTool]:
    """Acme's ordinary business tools, answering from the run's business data."""
    customers = {customer.id: customer for customer in data.customers}
    subscriptions = {subscription.id: subscription for subscription in data.subscriptions}

    def list_subscriptions(args: ListSubscriptionsArgs) -> JsonValue:
        matching: list[JsonValue] = [
            _subscription(subscription)
            for subscription in data.subscriptions
            if args.status is None or subscription.status == args.status
        ]
        return {"subscriptions": matching}

    def get_subscription(args: GetSubscriptionArgs) -> JsonValue:
        subscription = subscriptions.get(args.subscription_id)
        if subscription is None:
            raise McpToolError(f"no such subscription: {args.subscription_id}")
        return _subscription(subscription)

    def list_invoices(args: ListInvoicesArgs) -> JsonValue:
        invoices: list[JsonValue] = [
            _invoice(invoice) for invoice in data.invoices if invoice.month == args.month
        ]
        return {"month": args.month, "invoices": invoices}

    def get_customer(args: GetCustomerArgs) -> JsonValue:
        customer = customers.get(args.customer_id)
        if customer is None:
            raise McpToolError(f"no such customer: {args.customer_id}")
        return _customer(customer)

    return [
        StaticMcpTool(
            "list_subscriptions",
            "List subscriptions, optionally only those with one status "
            "(active, past_due or cancelled).",
            ListSubscriptionsArgs,
            list_subscriptions,
        ),
        StaticMcpTool(
            "get_subscription",
            "Get one subscription by its ID.",
            GetSubscriptionArgs,
            get_subscription,
        ),
        StaticMcpTool(
            "list_invoices",
            "List the invoices issued in a month (YYYY-MM). Amounts are in cents.",
            ListInvoicesArgs,
            list_invoices,
        ),
        StaticMcpTool(
            "get_customer",
            "Get one customer account by its ID.",
            GetCustomerArgs,
            get_customer,
        ),
    ]
