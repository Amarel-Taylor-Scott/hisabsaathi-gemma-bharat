"""Deterministic Decimal accounting over a validated extraction."""

from __future__ import annotations

from decimal import Decimal
from types import MappingProxyType

from .models import Extraction, Ledger, decimal_text

ZERO = Decimal("0")


def calculate_ledger(extraction: Extraction) -> Ledger:
    """Calculate ledger metrics without model inference or binary floating point."""

    totals = {
        (kind, channel): _sum_transactions(extraction, kind, channel)
        for kind in ("sale", "purchase", "expense")
        for channel in ("cash", "upi", "credit", "unknown")
    }
    gross_sales = sum((totals[("sale", channel)] for channel in _channels()), ZERO)
    purchases = sum((totals[("purchase", channel)] for channel in _channels()), ZERO)
    expenses = sum((totals[("expense", channel)] for channel in _channels()), ZERO)
    net_cash = totals[("sale", "cash")] - totals[("purchase", "cash")] - totals[("expense", "cash")]
    receipts = totals[("sale", "cash")] + totals[("sale", "upi")]
    operating_balance = gross_sales - purchases - expenses

    customer_credit = sum(
        (entry.amount_inr for entry in extraction.credit_entries if entry.direction == "customer_owes"),
        ZERO,
    )
    shop_credit = sum(
        (entry.amount_inr for entry in extraction.credit_entries if entry.direction == "shop_owes"),
        ZERO,
    )

    stock_notes = tuple(
        MappingProxyType({
            "fact_id": entry.id,
            "item": entry.item,
            "quantity": None if entry.quantity is None else decimal_text(entry.quantity),
            "unit": entry.unit,
            "state": entry.state,
        })
        for entry in extraction.stock
    )
    low_stock_items = tuple(
        dict.fromkeys(entry.item for entry in extraction.stock if entry.state == "reorder_requested")
    )
    reorder_notes = tuple(
        _reorder_note(entry.item, entry.quantity, entry.unit)
        for entry in extraction.stock
        if entry.state == "reorder_requested"
    )
    unknowns = tuple(
        [
            f"{entry.id}:{entry.field}:{entry.reason}"
            for entry in extraction.ambiguities
        ]
        + [
            f"{entry.id}:unknown payment channel for {entry.kind}"
            for entry in extraction.transactions
            if entry.channel == "unknown"
        ]
        + [
            f"{entry.id}:unknown stock quantity for {entry.item}"
            for entry in extraction.stock
            if entry.quantity is None
        ]
    )

    checks = {
        "gross_sales_equals_channels": gross_sales
        == totals[("sale", "cash")]
        + totals[("sale", "upi")]
        + totals[("sale", "credit")]
        + totals[("sale", "unknown")],
        "purchases_equals_channels": purchases
        == totals[("purchase", "cash")]
        + totals[("purchase", "upi")]
        + totals[("purchase", "credit")]
        + totals[("purchase", "unknown")],
        "expenses_equals_channels": expenses
        == totals[("expense", "cash")]
        + totals[("expense", "upi")]
        + totals[("expense", "credit")]
        + totals[("expense", "unknown")],
        "net_cash_equals_known_cash_flows": net_cash
        == totals[("sale", "cash")] - totals[("purchase", "cash")] - totals[("expense", "cash")],
        "operating_balance_equals_sales_less_outflows": operating_balance
        == gross_sales - purchases - expenses,
    }

    return Ledger(
        cash_sales_inr=totals[("sale", "cash")],
        upi_sales_inr=totals[("sale", "upi")],
        credit_sales_inr=totals[("sale", "credit")],
        unknown_channel_sales_inr=totals[("sale", "unknown")],
        gross_sales_inr=gross_sales,
        cash_purchases_inr=totals[("purchase", "cash")],
        upi_purchases_inr=totals[("purchase", "upi")],
        credit_purchases_inr=totals[("purchase", "credit")],
        unknown_channel_purchases_inr=totals[("purchase", "unknown")],
        purchases_inr=purchases,
        cash_expenses_inr=totals[("expense", "cash")],
        upi_expenses_inr=totals[("expense", "upi")],
        credit_expenses_inr=totals[("expense", "credit")],
        unknown_channel_expenses_inr=totals[("expense", "unknown")],
        expenses_inr=expenses,
        net_cash_change_inr=net_cash,
        recorded_receipts_inr=receipts,
        operating_balance_inr=operating_balance,
        known_customer_credit_inr=customer_credit,
        known_shop_credit_inr=shop_credit,
        stock_notes=stock_notes,
        low_stock_items=low_stock_items,
        reorder_notes=reorder_notes,
        unknowns=unknowns,
        arithmetic_checks=MappingProxyType(checks),
    )


def _channels() -> tuple[str, ...]:
    return ("cash", "upi", "credit", "unknown")


def _sum_transactions(extraction: Extraction, kind: str, channel: str) -> Decimal:
    return sum(
        (
            transaction.amount_inr
            for transaction in extraction.transactions
            if transaction.kind == kind and transaction.channel == channel
        ),
        ZERO,
    )


def _reorder_note(item: str, quantity: Decimal | None, unit: str | None) -> str:
    if quantity is None:
        return f"Reorder {item}; quantity not recorded"
    return f"Reorder {item}; recorded quantity {decimal_text(quantity)} {unit}"
