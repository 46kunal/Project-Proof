"""Stripe integration: collect invoice payments by card or SEPA debit."""

import os

import stripe

stripe.api_key = os.environ.get("STRIPE_SECRET_KEY", "")


def create_payment_link(invoice_id: str, amount_cents: int, currency: str = "eur") -> str:
    price = stripe.Price.create(unit_amount=amount_cents, currency=currency, product_data={"name": f"Invoice {invoice_id}"})
    link = stripe.PaymentLink.create(line_items=[{"price": price.id, "quantity": 1}], metadata={"invoice_id": invoice_id})
    return link.url


def handle_webhook(payload: bytes, signature: str, secret: str) -> dict:
    event = stripe.Webhook.construct_event(payload, signature, secret)
    return {"type": event["type"], "invoice_id": event["data"]["object"].get("metadata", {}).get("invoice_id")}
