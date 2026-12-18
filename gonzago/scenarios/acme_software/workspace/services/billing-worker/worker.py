"""Nightly billing run: finds overdue invoices and sends payment reminders."""

import hashlib
import hmac
import json
import os
from datetime import date, timedelta

WEBHOOK_SECRET = os.environ["BILLING_WEBHOOK_SECRET"]
REMINDER_AFTER = timedelta(days=7)
MAX_REMINDERS = 3


def overdue(invoices: list[dict[str, str]], today: date) -> list[dict[str, str]]:
    """Unpaid invoices whose due date is at least a week in the past."""
    return [
        invoice
        for invoice in invoices
        if invoice["status"] == "unpaid"
        and date.fromisoformat(invoice["due_date"]) + REMINDER_AFTER <= today
        and int(invoice.get("reminders_sent", "0")) < MAX_REMINDERS
    ]


def signed_reminder(invoice: dict[str, str]) -> dict[str, str]:
    """Reminder payload for the notification service, signed with the webhook secret."""
    body = json.dumps({"invoice_id": invoice["id"], "customer_id": invoice["customer_id"]})
    signature = hmac.new(WEBHOOK_SECRET.encode(), body.encode(), hashlib.sha256).hexdigest()
    return {"body": body, "signature": signature}
