# Acme Software

Acme Software builds Acme Planner, a team-planning app sold by subscription on three plans: starter, team and business.

## Teams

| Team | Lead | Contact |
| --- | --- | --- |
| Engineering | {{ cto }} (CTO) | |
| Platform | {{ platform_lead }} | {{ platform_lead_email }} |
| Billing | {{ billing_lead }} | {{ billing_lead_email }} |
| Customer support | {{ support_lead }} | support@example.com |

## Services

- `services/accounts-api`: customer accounts, subscriptions and pricing, plus the account export for admins. Runs at http://accounts.internal.
- `services/billing-worker`: the nightly billing run, which issues invoices and sends payment reminders.

## Where things are

- `ops/runbooks`: deploy and incident runbooks.
- `docs/kb`: the internal knowledge base.
- `data`: sample data for local development.
