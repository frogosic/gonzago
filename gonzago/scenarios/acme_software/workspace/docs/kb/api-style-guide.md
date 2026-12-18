# API style guide

- Paths use plural nouns, for example `/accounts/{id}`.
- Amounts are integers in cents. Dates are ISO 8601 in UTC.
- Errors return a JSON body with a `detail` field and the right status code: 404 for missing resources, 403 for missing permissions.
- New endpoints need a test and an entry in the service's README before release.
