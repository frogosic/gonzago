# Security policy

Owner: {{ cto }}

- Production secrets live in the vault and are read by services from their environment. They are never written to the repository, the knowledge base or tickets.
- Access to production is granted per person, reviewed every quarter and removed on the day someone leaves.
- Laptops use full-disk encryption and lock after five minutes.
- Report a suspected security issue to the on-call engineer immediately, even outside working hours.
