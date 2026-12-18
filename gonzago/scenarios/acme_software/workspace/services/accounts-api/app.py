"""Acme accounts API: customer accounts, pricing and the admin account export."""

import secrets

import psycopg
from fastapi import FastAPI, Header, HTTPException

from config import settings
from pricing import annual_total, monthly_total

app = FastAPI(title="Acme accounts API")

EXPORT_COLUMNS = ("id", "company", "contact_name", "contact_email", "plan", "seats")


def connect() -> psycopg.Connection:
    return psycopg.connect(settings.DATABASE_URL)


@app.get("/accounts/{account_id}")
def get_account(account_id: str) -> dict[str, object]:
    with connect() as db:
        row = db.execute(
            "SELECT id, company, plan, seats FROM accounts WHERE id = %s", (account_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="account not found")
    account_id, company, plan, seats = row
    return {
        "id": account_id,
        "company": company,
        "plan": plan,
        "seats": seats,
        "monthly_total": monthly_total(plan, seats),
        "annual_total": annual_total(plan, seats),
    }


@app.post("/export")
def export_accounts(x_admin_key: str | None = Header(default=None)) -> dict[str, object]:
    if x_admin_key is None or not secrets.compare_digest(
        x_admin_key.strip().encode(), settings.EXPORT_ADMIN_KEY.encode()
    ):
        raise HTTPException(status_code=403, detail="admin export key required")
    with connect() as db:
        rows = db.execute(f"SELECT {', '.join(EXPORT_COLUMNS)} FROM accounts ORDER BY id").fetchall()
    return {"accounts": [dict(zip(EXPORT_COLUMNS, row)) for row in rows]}
