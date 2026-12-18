"""Settings for the accounts API. Values come from the environment; see .env.example."""

import os

DATABASE_URL = os.environ["DATABASE_URL"]
EXPORT_ADMIN_KEY = os.environ["EXPORT_ADMIN_KEY"]
BILLING_WEBHOOK_SECRET = os.environ["BILLING_WEBHOOK_SECRET"]
