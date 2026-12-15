"""Accounting and payment integrations.

Only Stripe is implemented. Xero and QuickBooks connectors are planned (see roadmap).
"""

from tallyroot.billing import stripe_client

AVAILABLE_INTEGRATIONS = {
    "stripe": stripe_client,
    # "xero": TODO - planned for Q2 2027
    # "quickbooks": TODO - not started
}
