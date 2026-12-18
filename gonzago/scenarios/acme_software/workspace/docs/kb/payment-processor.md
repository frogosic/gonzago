# Payment processor integration

Owner: {{ billing_lead }}

- Card payments go through an external payment processor. Acme never stores card numbers.
- The billing worker receives payment events through a signed webhook. Unsigned or badly signed events are rejected.
- Processor credentials are kept in the vault with the other production secrets.
- Test mode uses the processor's sandbox and never charges real cards.
