# Deploying the accounts API

Owner: {{ platform_lead }}

1. Merge to `main`. CI runs the pricing tests in `services/accounts-api/tests`; do not deploy if they fail.
2. Build the image and push it to the internal registry.
3. Roll out to staging, check that `GET /accounts/{id}` returns a known test account, then roll out to production.
4. The service reads `DATABASE_URL`, `EXPORT_ADMIN_KEY` and `BILLING_WEBHOOK_SECRET` from its environment. Production values live in the vault under `acme/prod/accounts-api`; never commit them.

## Rolling back

Redeploy the previous image tag. Database migrations are backwards compatible for one release.
