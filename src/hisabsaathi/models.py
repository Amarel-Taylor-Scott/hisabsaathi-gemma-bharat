"""Immutable domain models used across extraction, accounting, and receipts."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Mapping


SUPPORTED_OUTPUT_LANGUAGES = frozenset({"English", "বাংলা", "हिन्दी"})


@dataclass(frozen=True)
class DailyNote:
    """A single shop note; its text is preserved byte-for-byte for hashing."""

    text: str
    note_id: str = "daily-note"
    language_hints: tuple[str, ...] = ()
    output_language: str = "English"

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("daily note text must be a non-empty string")
        if not isinstance(self.note_id, str) or not self.note_id.strip():
            raise ValueError("note_id must be a non-empty string")
        if not isinstance(self.language_hints, tuple) or not all(
            isinstance(value, str) and value.strip() for value in self.language_hints
        ):
            raise ValueError("language_hints must be a tuple of non-empty strings")
        if self.output_language not in SUPPORTED_OUTPUT_LANGUAGES:
            allowed = ", ".join(sorted(SUPPORTED_OUTPUT_LANGUAGES))
            raise ValueError(f"output_language must be one of: {allowed}")


@dataclass(frozen=True)
class SourceSpan:
    start: int
    end: int
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {"start": self.start, "end": self.end, "text": self.text}


@dataclass(frozen=True)
class Transaction:
    id: str
    kind: str
    channel: str
    amount_inr: Decimal
    note: str
    source_span: SourceSpan

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "channel": self.channel,
            "amount_inr": decimal_text(self.amount_inr),
            "note": self.note,
            "source_span": self.source_span.to_dict(),
        }


@dataclass(frozen=True)
class StockRecord:
    id: str
    item: str
    quantity: Decimal | None
    unit: str | None
    state: str
    source_span: SourceSpan

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "item": self.item,
            "quantity": None if self.quantity is None else decimal_text(self.quantity),
            "unit": self.unit,
            "state": self.state,
            "source_span": self.source_span.to_dict(),
        }


@dataclass(frozen=True)
class CreditEntry:
    id: str
    party_alias: str
    direction: str
    amount_inr: Decimal
    source_span: SourceSpan

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "party_alias": self.party_alias,
            "direction": self.direction,
            "amount_inr": decimal_text(self.amount_inr),
            "source_span": self.source_span.to_dict(),
        }


@dataclass(frozen=True)
class Ambiguity:
    id: str
    field: str
    reason: str
    candidates: tuple[str, ...]
    source_span: SourceSpan

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "field": self.field,
            "reason": self.reason,
            "candidates": list(self.candidates),
            "source_span": self.source_span.to_dict(),
        }


@dataclass(frozen=True)
class IgnoredInstruction:
    id: str
    text: str
    source_span: SourceSpan

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "source_span": self.source_span.to_dict(),
        }


@dataclass(frozen=True)
class Extraction:
    schema_version: str
    business_date: str | None
    language_mode: str
    transactions: tuple[Transaction, ...]
    stock: tuple[StockRecord, ...]
    credit_entries: tuple[CreditEntry, ...]
    ambiguities: tuple[Ambiguity, ...]
    ignored_instructions: tuple[IgnoredInstruction, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "business_date": self.business_date,
            "language_mode": self.language_mode,
            "transactions": [value.to_dict() for value in self.transactions],
            "stock": [value.to_dict() for value in self.stock],
            "credit_entries": [value.to_dict() for value in self.credit_entries],
            "ambiguities": [value.to_dict() for value in self.ambiguities],
            "ignored_instructions": [value.to_dict() for value in self.ignored_instructions],
        }

    def records_by_id(self) -> dict[str, Any]:
        records = (
            *self.transactions,
            *self.stock,
            *self.credit_entries,
            *self.ambiguities,
            *self.ignored_instructions,
        )
        return {record.id: record for record in records}


@dataclass(frozen=True)
class Ledger:
    cash_sales_inr: Decimal
    upi_sales_inr: Decimal
    credit_sales_inr: Decimal
    unknown_channel_sales_inr: Decimal
    gross_sales_inr: Decimal
    cash_purchases_inr: Decimal
    upi_purchases_inr: Decimal
    credit_purchases_inr: Decimal
    unknown_channel_purchases_inr: Decimal
    purchases_inr: Decimal
    cash_expenses_inr: Decimal
    upi_expenses_inr: Decimal
    credit_expenses_inr: Decimal
    unknown_channel_expenses_inr: Decimal
    expenses_inr: Decimal
    net_cash_change_inr: Decimal
    recorded_receipts_inr: Decimal
    operating_balance_inr: Decimal
    known_customer_credit_inr: Decimal
    known_shop_credit_inr: Decimal
    stock_notes: tuple[Mapping[str, Any], ...]
    low_stock_items: tuple[str, ...]
    reorder_notes: tuple[str, ...]
    unknowns: tuple[str, ...]
    arithmetic_checks: Mapping[str, bool]

    def numeric_values(self) -> dict[str, Decimal]:
        return {
            key: value
            for key, value in self.__dict__.items()
            if isinstance(value, Decimal)
        }

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in self.__dict__.items():
            if isinstance(value, Decimal):
                result[key] = decimal_text(value)
            elif isinstance(value, tuple):
                result[key] = [dict(item) if isinstance(item, Mapping) else item for item in value]
            elif isinstance(value, Mapping):
                result[key] = dict(value)
            else:
                result[key] = value
        return result


@dataclass(frozen=True)
class ActionCard:
    id: str
    title: str
    body: str
    priority: str
    fact_ids: tuple[str, ...]
    value_refs: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "body": self.body,
            "priority": self.priority,
            "fact_ids": list(self.fact_ids),
            "value_refs": list(self.value_refs),
        }


@dataclass(frozen=True)
class ActionCards:
    schema_version: str
    cards: tuple[ActionCard, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "cards": [card.to_dict() for card in self.cards],
        }


@dataclass(frozen=True)
class RunReceipt:
    receipt_version: str
    model_id: str
    note_sha256: str
    extraction_sha256: str
    ledger_sha256: str
    actions_sha256: str
    run_sha256: str
    run_id: str

    def to_dict(self) -> dict[str, str]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class PipelineResult:
    extraction: Extraction
    ledger: Ledger
    actions: ActionCards
    receipt: RunReceipt

    def to_dict(self) -> dict[str, Any]:
        return {
            "extraction": self.extraction.to_dict(),
            "ledger": self.ledger.to_dict(),
            "actions": self.actions.to_dict(),
            "receipt": self.receipt.to_dict(),
        }


def decimal_text(value: Decimal) -> str:
    """Canonical, non-exponential Decimal rendering used in hashes and JSON."""

    rendered = format(value, "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    if rendered in {"", "-0"}:
        return "0"
    return rendered
