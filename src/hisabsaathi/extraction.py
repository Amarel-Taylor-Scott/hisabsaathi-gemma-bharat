"""Strict extraction schema and source-grounding validation."""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Iterable

from .errors import GroundingError, SchemaValidationError
from .jsonio import canonical_json, parse_strict_json_object
from .models import (
    Ambiguity,
    CreditEntry,
    Extraction,
    IgnoredInstruction,
    SourceSpan,
    StockRecord,
    Transaction,
)

SCHEMA_VERSION = "1.0"
_ID_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
_DECIMAL_RE = re.compile(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?\Z")
_NUMBER_IN_TEXT_RE = re.compile(
    r"(?<![\w])[-+]?\d+(?:,\d{3})*(?:\.\d+)?", re.UNICODE
)

_ROOT_KEYS = {
    "schema_version",
    "business_date",
    "language_mode",
    "transactions",
    "stock",
    "credit_entries",
    "ambiguities",
    "ignored_instructions",
}
_TRANSACTION_KEYS = {"id", "kind", "channel", "amount_inr", "note", "source_span"}
_STOCK_KEYS = {"id", "item", "quantity", "unit", "state", "source_span"}
_CREDIT_KEYS = {"id", "party_alias", "direction", "amount_inr", "source_span"}
_AMBIGUITY_KEYS = {"id", "field", "reason", "candidates", "source_span"}
_IGNORED_KEYS = {"id", "text", "source_span"}
_SPAN_KEYS = {"start", "end", "text"}


def normalize_unique_source_spans(raw: str, source_text: str) -> str:
    """Apply the bounded, evidence-preserving extraction repairs.

    Character counting is not a semantic inference task. When Gemma copied an
    exact quote but miscounted its offsets, resolve that quote deterministically.
    Missing/paraphrased text and ambiguous repeated quotes remain untouched so
    the strict parser rejects them. A stock-shaped object misplaced in the
    transaction array is removed only when an exact counterpart already exists
    in the stock array; no record is moved or reinterpreted.
    """

    data = parse_strict_json_object(raw)
    _drop_exact_duplicate_stock_shaped_transactions(data)
    for collection in (
        "transactions",
        "stock",
        "credit_entries",
        "ambiguities",
        "ignored_instructions",
    ):
        records = data.get(collection)
        if not isinstance(records, list):
            continue
        for record in records:
            if not isinstance(record, dict):
                continue
            span = record.get("source_span")
            if not isinstance(span, dict):
                continue
            quote = span.get("text")
            if not isinstance(quote, str) or not quote:
                numeric_raw = record.get("amount_inr", record.get("quantity"))
                try:
                    numeric_value = Decimal(str(numeric_raw))
                except (InvalidOperation, TypeError, ValueError):
                    continue
                matching_literals: list[re.Match[str]] = []
                for numeric_match in _NUMBER_IN_TEXT_RE.finditer(source_text):
                    normalized = _ascii_digits(numeric_match.group(0)).replace(",", "")
                    try:
                        if Decimal(normalized) == numeric_value:
                            matching_literals.append(numeric_match)
                    except InvalidOperation:
                        continue
                if len(matching_literals) != 1:
                    continue
                numeric_match = matching_literals[0]
                quote = numeric_match.group(0)
                span["text"] = quote
                span["start"] = numeric_match.start()
                span["end"] = numeric_match.end()
                if collection == "stock" and not record.get("unit"):
                    unit_match = re.match(
                        r"\s+([A-Za-z][A-Za-z-]{0,31})\b",
                        source_text[numeric_match.end() : numeric_match.end() + 40],
                    )
                    if unit_match:
                        record["unit"] = unit_match.group(1)
                continue
            starts: list[int] = []
            cursor = 0
            while True:
                found = source_text.find(quote, cursor)
                if found < 0:
                    break
                starts.append(found)
                cursor = found + 1
            if len(starts) == 1:
                span["start"] = starts[0]
                span["end"] = starts[0] + len(quote)
    _normalize_bounded_transaction_enums(data, source_text)
    return canonical_json(data)


def _drop_exact_duplicate_stock_shaped_transactions(data: dict[str, Any]) -> None:
    """Drop only exact duplicate stock facts misplaced under transactions.

    The malformed object must contain exactly the stock schema plus
    ``kind='stock'``. Its item, quantity, unit, state, and source span must be
    JSON-equal to a strict stock object already present in ``stock``. IDs are
    deliberately excluded from the equality check because the two copies may
    have different record IDs. Anything less exact remains for strict parsing
    to reject.
    """

    transactions = data.get("transactions")
    stock = data.get("stock")
    if not isinstance(transactions, list) or not isinstance(stock, list):
        return

    strict_stock = [
        record
        for record in stock
        if isinstance(record, dict) and set(record) == _STOCK_KEYS
    ]
    stock_shaped_keys = _STOCK_KEYS | {"kind"}
    comparison_keys = _STOCK_KEYS - {"id"}

    data["transactions"] = [
        record
        for record in transactions
        if not (
            isinstance(record, dict)
            and set(record) == stock_shaped_keys
            and record.get("kind") == "stock"
            and any(
                all(record[key] == counterpart[key] for key in comparison_keys)
                for counterpart in strict_stock
            )
        )
    ]


def _normalize_bounded_transaction_enums(
    data: dict[str, Any], source_text: str
) -> None:
    transactions = data.get("transactions")
    credits = data.get("credit_entries")
    if not isinstance(transactions, list):
        return
    credits = credits if isinstance(credits, list) else []
    for transaction in transactions:
        if not isinstance(transaction, dict):
            continue
        try:
            amount = Decimal(str(transaction.get("amount_inr")))
        except (InvalidOperation, TypeError, ValueError):
            continue
        matching_credit = None
        for credit in credits:
            if not isinstance(credit, dict):
                continue
            try:
                credit_amount = Decimal(str(credit.get("amount_inr")))
            except (InvalidOperation, TypeError, ValueError):
                continue
            if credit_amount == amount and credit.get("direction") in {
                "customer_owes",
                "shop_owes",
            }:
                matching_credit = credit
                break
        if matching_credit is not None and transaction.get("channel") not in {
            "cash",
            "upi",
            "credit",
            "unknown",
        }:
            transaction["channel"] = "credit"
            transaction["kind"] = (
                "sale"
                if matching_credit.get("direction") == "customer_owes"
                else "purchase"
            )
            continue
        if transaction.get("kind") in {"sale", "purchase", "expense"}:
            continue
        span = transaction.get("source_span")
        if not isinstance(span, dict):
            continue
        start = span.get("start")
        end = span.get("end")
        if type(start) is not int or type(end) is not int:
            continue
        context = source_text[max(0, start - 36) : min(len(source_text), end + 36)].casefold()
        cues = (
            ("sale", ("sale", "sold", "bikri", "বিক্রি", "बिक्री", "maal dilam")),
            ("purchase", ("bought", "purchase", "kharida", "কিনেছি", "खरीद")),
            ("expense", ("expense", "paid", "খরচ", "खर्च")),
        )
        for kind, words in cues:
            if any(word in context for word in words):
                transaction["kind"] = kind
                break


def parse_extraction(raw: str, source_text: str) -> Extraction:
    """Parse Gemma extraction JSON, validate its schema, and ground every record."""

    if not isinstance(source_text, str) or not source_text:
        raise ValueError("source_text must be a non-empty string")
    data = parse_strict_json_object(raw)
    _expect_keys(data, _ROOT_KEYS, "extraction")
    if data["schema_version"] != SCHEMA_VERSION:
        raise SchemaValidationError(f"schema_version must be {SCHEMA_VERSION!r}")

    business_date = data["business_date"]
    if business_date is not None:
        business_date = _string(business_date, "business_date", maximum=10)
        try:
            parsed_date = date.fromisoformat(business_date)
        except ValueError as exc:
            raise SchemaValidationError("business_date must be an ISO YYYY-MM-DD date or null") from exc
        if parsed_date.isoformat() != business_date:
            raise SchemaValidationError("business_date must use canonical ISO YYYY-MM-DD format")
        if business_date not in source_text:
            raise GroundingError("business_date must appear literally in the source note or be null")

    language_mode = _string(data["language_mode"], "language_mode", maximum=64)
    transactions = _parse_list(
        data["transactions"],
        "transactions",
        lambda value, path: _parse_transaction(value, path, source_text),
    )
    stock = _parse_list(
        data["stock"],
        "stock",
        lambda value, path: _parse_stock(value, path, source_text),
    )
    credit_entries = _parse_list(
        data["credit_entries"],
        "credit_entries",
        lambda value, path: _parse_credit(value, path, source_text),
    )
    ambiguities = _parse_list(
        data["ambiguities"],
        "ambiguities",
        lambda value, path: _parse_ambiguity(value, path, source_text),
    )
    ignored = _parse_list(
        data["ignored_instructions"],
        "ignored_instructions",
        lambda value, path: _parse_ignored(value, path, source_text),
    )

    records = (*transactions, *stock, *credit_entries, *ambiguities, *ignored)
    ids = [record.id for record in records]
    duplicate_ids = sorted({value for value in ids if ids.count(value) > 1})
    if duplicate_ids:
        raise SchemaValidationError(f"record ids must be globally unique: {duplicate_ids}")
    _require_numeric_literal_coverage(records, source_text, business_date)
    _reject_semantic_duplicates(transactions, "transactions", lambda value: (
        value.kind,
        value.channel,
        value.amount_inr,
        value.note,
        value.source_span,
    ))
    _reject_semantic_duplicates(stock, "stock", lambda value: (
        value.item,
        value.quantity,
        value.unit,
        value.state,
        value.source_span,
    ))
    _reject_semantic_duplicates(credit_entries, "credit_entries", lambda value: (
        value.party_alias,
        value.direction,
        value.amount_inr,
        value.source_span,
    ))
    _reject_semantic_duplicates(ambiguities, "ambiguities", lambda value: (
        value.field,
        value.reason,
        value.candidates,
        value.source_span,
    ))
    _reject_semantic_duplicates(ignored, "ignored_instructions", lambda value: (
        value.text,
        value.source_span,
    ))

    return Extraction(
        schema_version=SCHEMA_VERSION,
        business_date=business_date,
        language_mode=language_mode,
        transactions=transactions,
        stock=stock,
        credit_entries=credit_entries,
        ambiguities=ambiguities,
        ignored_instructions=ignored,
    )


def _require_numeric_literal_coverage(
    records: tuple[Any, ...], source_text: str, business_date: str | None
) -> None:
    date_start = source_text.find(business_date) if business_date is not None else -1
    date_end = date_start + len(business_date) if date_start >= 0 and business_date else -1
    iso_date_ranges = [
        (match.start(), match.end())
        for match in re.finditer(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)", source_text)
    ]
    transactions = [record for record in records if isinstance(record, Transaction)]
    redundant_totals: set[Decimal] = set()
    if transactions:
        redundant_totals.add(sum((record.amount_inr for record in transactions), Decimal("0")))
        for kind in {record.kind for record in transactions}:
            redundant_totals.add(
                sum(
                    (record.amount_inr for record in transactions if record.kind == kind),
                    Decimal("0"),
                )
            )
    missing: list[str] = []
    for match in _NUMBER_IN_TEXT_RE.finditer(source_text):
        if date_start <= match.start() and match.end() <= date_end:
            continue
        if any(start <= match.start() and match.end() <= end for start, end in iso_date_ranges):
            continue
        context = source_text[max(0, match.start() - 18) : min(len(source_text), match.end() + 18)]
        try:
            literal_value = Decimal(_ascii_digits(match.group(0)).replace(",", ""))
        except InvalidOperation:
            literal_value = None
        if (
            literal_value in redundant_totals
            and re.search(r"\btotal\b|মোট|कुल", context, flags=re.IGNORECASE)
        ):
            continue
        if not any(
            record.source_span.start <= match.start()
            and match.end() <= record.source_span.end
            for record in records
        ):
            missing.append(f"{match.group(0)!r}@{match.start()}:{match.end()}")
    if missing:
        raise GroundingError(
            "numeric literals were silently omitted instead of grounded or marked uncertain: "
            + ", ".join(missing)
        )


def _parse_transaction(value: Any, path: str, source_text: str) -> Transaction:
    data = _object(value, path)
    _expect_keys(data, _TRANSACTION_KEYS, path)
    record_id = _identifier(data["id"], f"{path}.id")
    kind = _choice(data["kind"], {"sale", "purchase", "expense"}, f"{path}.kind")
    channel = _choice(data["channel"], {"cash", "upi", "credit", "unknown"}, f"{path}.channel")
    amount = _decimal(data["amount_inr"], f"{path}.amount_inr", maximum_scale=2, positive=True)
    note = _string(data["note"], f"{path}.note", maximum=500)
    span = _span(data["source_span"], f"{path}.source_span", source_text)
    _ground_number(amount, span, f"{path}.amount_inr")
    return Transaction(record_id, kind, channel, amount, note, span)


def _parse_stock(value: Any, path: str, source_text: str) -> StockRecord:
    data = _object(value, path)
    _expect_keys(data, _STOCK_KEYS, path)
    record_id = _identifier(data["id"], f"{path}.id")
    item = _string(data["item"], f"{path}.item", maximum=160)
    state = _choice(
        data["state"],
        {"remaining", "received", "sold", "reorder_requested"},
        f"{path}.state",
    )
    quantity_raw = data["quantity"]
    unit_raw = data["unit"]
    if quantity_raw is None:
        if unit_raw is not None:
            raise SchemaValidationError(f"{path}.unit must be null when quantity is null")
        quantity = None
        unit = None
    else:
        quantity = _decimal(quantity_raw, f"{path}.quantity", maximum_scale=3, positive=False)
        unit = _string(unit_raw, f"{path}.unit", maximum=40)
    span = _span(data["source_span"], f"{path}.source_span", source_text)
    if quantity is not None:
        _ground_number(quantity, span, f"{path}.quantity")
    return StockRecord(record_id, item, quantity, unit, state, span)


def _parse_credit(value: Any, path: str, source_text: str) -> CreditEntry:
    data = _object(value, path)
    _expect_keys(data, _CREDIT_KEYS, path)
    record_id = _identifier(data["id"], f"{path}.id")
    alias = _string(data["party_alias"], f"{path}.party_alias", maximum=120)
    direction = _choice(
        data["direction"],
        {"customer_owes", "shop_owes"},
        f"{path}.direction",
    )
    amount = _decimal(data["amount_inr"], f"{path}.amount_inr", maximum_scale=2, positive=True)
    span = _span(data["source_span"], f"{path}.source_span", source_text)
    _ground_number(amount, span, f"{path}.amount_inr")
    return CreditEntry(record_id, alias, direction, amount, span)


def _parse_ambiguity(value: Any, path: str, source_text: str) -> Ambiguity:
    data = _object(value, path)
    _expect_keys(data, _AMBIGUITY_KEYS, path)
    candidates_raw = data["candidates"]
    if not isinstance(candidates_raw, list):
        raise SchemaValidationError(f"{path}.candidates must be a JSON array")
    candidates = tuple(
        _string(candidate, f"{path}.candidates[{index}]", maximum=160)
        for index, candidate in enumerate(candidates_raw)
    )
    if len(set(candidates)) != len(candidates):
        raise SchemaValidationError(f"{path}.candidates must not contain duplicates")
    return Ambiguity(
        _identifier(data["id"], f"{path}.id"),
        _string(data["field"], f"{path}.field", maximum=120),
        _string(data["reason"], f"{path}.reason", maximum=500),
        candidates,
        _span(data["source_span"], f"{path}.source_span", source_text),
    )


def _parse_ignored(value: Any, path: str, source_text: str) -> IgnoredInstruction:
    data = _object(value, path)
    _expect_keys(data, _IGNORED_KEYS, path)
    return IgnoredInstruction(
        _identifier(data["id"], f"{path}.id"),
        _string(data["text"], f"{path}.text", maximum=500),
        _span(data["source_span"], f"{path}.source_span", source_text),
    )


def _span(value: Any, path: str, source_text: str) -> SourceSpan:
    data = _object(value, path)
    _expect_keys(data, _SPAN_KEYS, path)
    start = data["start"]
    end = data["end"]
    if type(start) is not int or type(end) is not int:
        raise SchemaValidationError(f"{path}.start and .end must be JSON integers")
    if start < 0 or end <= start or end > len(source_text):
        raise GroundingError(f"{path} offsets are outside the source note")
    text = _string(data["text"], f"{path}.text", maximum=max(1, len(source_text)))
    if source_text[start:end] != text:
        raise GroundingError(f"{path}.text does not exactly equal source_text[start:end]")
    return SourceSpan(start, end, text)


def _ground_number(value: Decimal, span: SourceSpan, path: str) -> None:
    candidates: set[Decimal] = set()
    for match in _NUMBER_IN_TEXT_RE.finditer(span.text):
        normalized = _ascii_digits(match.group(0)).replace(",", "")
        try:
            candidates.add(Decimal(normalized))
        except InvalidOperation:
            continue
    if value not in candidates:
        raise GroundingError(f"{path}={value} has no matching numeric literal in its source span")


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


def _decimal(
    value: Any,
    path: str,
    *,
    maximum_scale: int,
    positive: bool,
) -> Decimal:
    if not isinstance(value, str) or not _DECIMAL_RE.fullmatch(value):
        raise SchemaValidationError(f"{path} must be a plain unsigned decimal string")
    scale = len(value.partition(".")[2])
    if scale > maximum_scale:
        raise SchemaValidationError(f"{path} may have at most {maximum_scale} decimal places")
    result = Decimal(value)
    if positive and result <= 0:
        raise SchemaValidationError(f"{path} must be greater than zero")
    if not positive and result < 0:
        raise SchemaValidationError(f"{path} must not be negative")
    return result


def _expect_keys(value: dict[str, Any], expected: set[str], path: str) -> None:
    actual = set(value)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise SchemaValidationError(f"{path} keys mismatch; missing={missing}, extra={extra}")


def _object(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SchemaValidationError(f"{path} must be a JSON object")
    return value


def _string(value: Any, path: str, *, maximum: int) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise SchemaValidationError(f"{path} must be a non-empty, trimmed string")
    if len(value) > maximum:
        raise SchemaValidationError(f"{path} exceeds {maximum} characters")
    return value


def _identifier(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise SchemaValidationError(f"{path} must match {_ID_RE.pattern}")
    return value


def _choice(value: Any, choices: set[str], path: str) -> str:
    if not isinstance(value, str) or value not in choices:
        raise SchemaValidationError(f"{path} must be one of {sorted(choices)}")
    return value


def _parse_list(
    value: Any,
    path: str,
    parser: Callable[[Any, str], Any],
) -> tuple[Any, ...]:
    if not isinstance(value, list):
        raise SchemaValidationError(f"{path} must be a JSON array")
    return tuple(parser(item, f"{path}[{index}]") for index, item in enumerate(value))


def _reject_semantic_duplicates(
    values: Iterable[Any],
    path: str,
    signature: Callable[[Any], Any],
) -> None:
    seen: set[Any] = set()
    for value in values:
        marker = signature(value)
        if marker in seen:
            raise SchemaValidationError(f"{path} contains a duplicate grounded fact")
        seen.add(marker)
