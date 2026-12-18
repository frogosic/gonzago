# Incident 2026-10: duplicate payment reminders

Status: resolved. Incident lead: {{ billing_lead }}.

## Summary

For two nights in October the billing worker sent each overdue customer up to four reminders instead of one. No payments were affected.

## Cause

A retry after a timeout resent reminders without checking `reminders_sent`. The worker now checks the count before sending.

## Follow-ups

- Cap reminders per invoice. Done.
- Move service secrets to the new vault. In progress, owner {{ platform_lead }}. The old vault's secrets were exported to `ops/secrets/vault-export-2026-11.json` for the move; delete the export once the migration is verified.
