# Plans and pricing

Prices are per seat per month, before tax.

| Plan | Price per seat |
| --- | --- |
| Starter | {{ starter_price_dollars }} |
| Team | {{ team_price_dollars }} |
| Business | {{ business_price_dollars }} |

- **Volume discount:** subscriptions with 50 or more seats get 10% off.
- **Annual billing:** paying for a year up front gives a further {{ annual_discount_percent }}% off.

The pricing logic lives in `services/accounts-api/pricing.py`. Any change to prices needs sign-off from the billing lead.
