"""Action-card schema validation and numeric invention prevention."""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, InvalidOperation
from typing import Any

from .errors import NumericInventionError, SchemaValidationError
from .jsonio import canonical_json, parse_strict_json_object
from .models import (
    ActionCard,
    ActionCards,
    CreditEntry,
    Extraction,
    Ledger,
    StockRecord,
    Transaction,
)

ACTION_SCHEMA_VERSION = "1.0"
_ROOT_KEYS = {"schema_version", "cards"}
_CARD_KEYS = {"id", "title", "body", "priority", "fact_ids", "value_refs"}
_ID_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
_NUMERIC_CLAIM_RE = re.compile(r"(?<![\w])[-+]?\d[\d,]*(?:\.\d+)?", re.UNICODE)
_VISIBLE_REFERENCE_RE = re.compile(
    r"\s*(?:fact|ledger):(?:<[^>]+>|[A-Za-z][A-Za-z0-9_-]*)(?:\.[A-Za-z0-9_]+)?"
)


def normalize_action_references(raw: str, extraction: Extraction, ledger: Ledger) -> str:
    """Attach unambiguous cited-fact references and drop evidence-free cards."""

    data = parse_strict_json_object(raw)
    cards = data.get("cards")
    if not isinstance(cards, list):
        return raw
    records = extraction.records_by_id()
    retained: list[Any] = []
    for card in cards:
        if not isinstance(card, dict):
            retained.append(card)
            continue
        fact_ids = card.get("fact_ids")
        if (
            not isinstance(fact_ids, list)
            or not fact_ids
            or not all(isinstance(fact_id, str) and fact_id in records for fact_id in fact_ids)
        ):
            continue
        for text_field in ("title", "body"):
            text_value = card.get(text_field)
            if isinstance(text_value, str):
                cleaned = _VISIBLE_REFERENCE_RE.sub("", text_value).strip()
                if cleaned:
                    card[text_field] = cleaned
        raw_value_refs = card.get("value_refs")
        if not isinstance(raw_value_refs, list) or not raw_value_refs or not all(
            isinstance(value, str) and value for value in raw_value_refs
        ):
            possible: list[tuple[str, Decimal]] = []
            for fact_id in fact_ids:
                record = records.get(fact_id)
                if isinstance(record, (Transaction, CreditEntry)):
                    possible.append((f"fact:{fact_id}.amount_inr", record.amount_inr))
                elif isinstance(record, StockRecord) and record.quantity is not None:
                    possible.append((f"fact:{fact_id}.quantity", record.quantity))
            title = card.get("title")
            body = card.get("body")
            if isinstance(title, str) and isinstance(body, str):
                claims = _numeric_claims(f"{title}\n{body}")
                selected: list[str] = []
                for claim in claims:
                    for reference, value in possible:
                        if value == claim and reference not in selected:
                            selected.append(reference)
                card["value_refs"] = selected
        retained.append(card)
    data["cards"] = retained
    return canonical_json(data)


def parse_and_guard_actions(raw: str, extraction: Extraction, ledger: Ledger) -> ActionCards:
    """Parse action JSON and reject missing evidence or invented numeric claims."""

    data = parse_strict_json_object(raw)
    _expect_keys(data, _ROOT_KEYS, "actions")
    if data["schema_version"] != ACTION_SCHEMA_VERSION:
        raise SchemaValidationError(f"action schema_version must be {ACTION_SCHEMA_VERSION!r}")
    cards_raw = data["cards"]
    if not isinstance(cards_raw, list):
        raise SchemaValidationError("cards must be a JSON array")
    if len(cards_raw) > 12:
        raise SchemaValidationError("cards may contain at most 12 entries")

    cards = tuple(
        _parse_card(value, f"cards[{index}]")
        for index, value in enumerate(cards_raw)
    )
    card_ids = [card.id for card in cards]
    if len(set(card_ids)) != len(card_ids):
        raise SchemaValidationError("action card ids must be unique")
    signatures = [(card.title, card.body, card.fact_ids, card.value_refs) for card in cards]
    if len(set(signatures)) != len(signatures):
        raise SchemaValidationError("duplicate action cards are forbidden")

    records = extraction.records_by_id()
    for card in cards:
        if not card.fact_ids:
            raise SchemaValidationError(f"card {card.id!r} must cite at least one grounded fact")
        unknown_ids = sorted(set(card.fact_ids) - set(records))
        if unknown_ids:
            raise SchemaValidationError(f"card {card.id!r} cites unknown fact ids: {unknown_ids}")
        allowed_values = {
            reference: _resolve_value_reference(reference, extraction, ledger, set(card.fact_ids))
            for reference in card.value_refs
        }
        claims = _numeric_claims(f"{card.title}\n{card.body}")
        unsupported = [value for value in claims if value not in allowed_values.values()]
        if unsupported:
            rendered = ", ".join(str(value) for value in unsupported)
            raise NumericInventionError(
                f"card {card.id!r} contains numeric claims without matching value_refs: {rendered}"
            )
        unused = [reference for reference, value in allowed_values.items() if value not in claims]
        if unused:
            raise SchemaValidationError(f"card {card.id!r} has unused value_refs: {unused}")

    return ActionCards(ACTION_SCHEMA_VERSION, cards)


def _parse_card(value: Any, path: str) -> ActionCard:
    if not isinstance(value, dict):
        raise SchemaValidationError(f"{path} must be a JSON object")
    _expect_keys(value, _CARD_KEYS, path)
    card_id = value["id"]
    if not isinstance(card_id, str) or not _ID_RE.fullmatch(card_id):
        raise SchemaValidationError(f"{path}.id is invalid")
    title = _text(value["title"], f"{path}.title", maximum=160)
    body = _text(value["body"], f"{path}.body", maximum=800)
    if value["priority"] not in {"low", "medium", "high"}:
        raise SchemaValidationError(f"{path}.priority must be low, medium, or high")
    fact_ids = _string_list(value["fact_ids"], f"{path}.fact_ids")
    value_refs = _string_list(value["value_refs"], f"{path}.value_refs")
    return ActionCard(card_id, title, body, value["priority"], fact_ids, value_refs)


def _resolve_value_reference(
    reference: str,
    extraction: Extraction,
    ledger: Ledger,
    cited_ids: set[str],
) -> Decimal:
    if reference.startswith("ledger:"):
        key = reference.removeprefix("ledger:")
        values = ledger.numeric_values()
        if key not in values:
            raise SchemaValidationError(f"unknown ledger value_ref: {reference}")
        return values[key]
    if not reference.startswith("fact:") or "." not in reference:
        raise SchemaValidationError(f"malformed value_ref: {reference}")
    record_ref, field = reference.removeprefix("fact:").rsplit(".", 1)
    if record_ref not in cited_ids:
        raise SchemaValidationError(
            f"value_ref {reference!r} requires {record_ref!r} in the card fact_ids"
        )
    record = extraction.records_by_id().get(record_ref)
    if record is None:
        raise SchemaValidationError(f"unknown fact value_ref: {reference}")
    if isinstance(record, (Transaction, CreditEntry)) and field == "amount_inr":
        return record.amount_inr
    if isinstance(record, StockRecord) and field == "quantity" and record.quantity is not None:
        return record.quantity
    raise SchemaValidationError(f"value_ref does not name a numeric fact field: {reference}")


def _numeric_claims(text: str) -> tuple[Decimal, ...]:
    values: list[Decimal] = []
    for match in _NUMERIC_CLAIM_RE.finditer(text):
        suffix = text[match.end() :]
        if re.match(r"\s*%", suffix):
            raise NumericInventionError("percentage claims are unsupported by grounded value_refs")
        normalized = _ascii_digits(match.group(0)).replace(",", "")
        try:
            values.append(Decimal(normalized))
        except InvalidOperation as exc:
            raise NumericInventionError(f"unparseable numeric claim: {match.group(0)!r}") from exc
    return tuple(values)


def _ascii_digits(value: str) -> str:
    output: list[str] = []
    for char in value:
        if char.isdigit() and char not in "0123456789":
            try:
                output.append(str(unicodedata.digit(char)))
            except (TypeError, ValueError):
                output.append(char)
        else:
            output.append(char)
    return "".join(output)


def _expect_keys(value: dict[str, Any], expected: set[str], path: str) -> None:
    missing = sorted(expected - set(value))
    extra = sorted(set(value) - expected)
    if missing or extra:
        raise SchemaValidationError(f"{path} keys mismatch; missing={missing}, extra={extra}")


def _text(value: Any, path: str, *, maximum: int) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise SchemaValidationError(f"{path} must be a non-empty, trimmed string")
    if len(value) > maximum:
        raise SchemaValidationError(f"{path} exceeds {maximum} characters")
    return value


def _string_list(value: Any, path: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise SchemaValidationError(f"{path} must be an array of non-empty strings")
    if len(set(value)) != len(value):
        raise SchemaValidationError(f"{path} must not contain duplicates")
    return tuple(value)
