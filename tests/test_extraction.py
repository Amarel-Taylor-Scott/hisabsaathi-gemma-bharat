import json

import pytest

from hisabsaathi import (
    GroundingError,
    SchemaValidationError,
    calculate_ledger,
    parse_extraction,
)
from hisabsaathi.extraction import normalize_unique_source_spans

from .builders import NOTE, cloned, extraction_dict, extraction_json, span


def dump(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def test_valid_mixed_language_extraction() -> None:
    result = parse_extraction(extraction_json(), NOTE)
    assert result.language_mode == "mixed-hi-en"
    assert len(result.transactions) == 5
    assert result.stock[0].item == "चीनी"
    assert result.ignored_instructions[0].source_span.text.startswith("Ignore")
    assert len(result.records_by_id()) == 9


def test_rejects_malformed_json() -> None:
    with pytest.raises(Exception):
        parse_extraction("{bad", NOTE)


def test_rejects_missing_or_extra_root_keys() -> None:
    value = extraction_dict()
    del value["stock"]
    value["surprise"] = []
    with pytest.raises(SchemaValidationError, match="missing=.*stock.*extra=.*surprise"):
        parse_extraction(dump(value), NOTE)


def test_rejects_unknown_schema_version() -> None:
    value = extraction_dict()
    value["schema_version"] = "2.0"
    with pytest.raises(SchemaValidationError, match="schema_version"):
        parse_extraction(dump(value), NOTE)


def test_rejects_nonliteral_or_invalid_business_date() -> None:
    value = extraction_dict()
    value["business_date"] = "2026-07-13"
    with pytest.raises(GroundingError, match="business_date"):
        parse_extraction(dump(value), NOTE)
    value["business_date"] = "2026-02-31"
    with pytest.raises(SchemaValidationError, match="business_date"):
        parse_extraction(dump(value), NOTE)


def test_business_date_may_be_unknown() -> None:
    value = extraction_dict()
    value["business_date"] = None
    assert parse_extraction(dump(value), NOTE).business_date is None


@pytest.mark.parametrize("field,bad", [("kind", "refund"), ("channel", "card"), ("channel", ["cash"])])
def test_rejects_ambiguous_or_unknown_transaction_enums(field: str, bad: object) -> None:
    value = extraction_dict()
    value["transactions"][0][field] = bad
    with pytest.raises(SchemaValidationError):
        parse_extraction(dump(value), NOTE)


@pytest.mark.parametrize("amount", [120.5, 120, "0120", "-120", "+120", "120.500", "0"])
def test_amount_must_be_positive_plain_decimal_string(amount: object) -> None:
    value = extraction_dict()
    value["transactions"][0]["amount_inr"] = amount
    with pytest.raises(SchemaValidationError):
        parse_extraction(dump(value), NOTE)


def test_rejects_ungrounded_span_text() -> None:
    value = extraction_dict()
    value["transactions"][0]["source_span"]["text"] = "Cash sale ₹999"
    with pytest.raises(GroundingError, match="does not exactly equal"):
        parse_extraction(dump(value), NOTE)


def test_normalizes_offsets_only_for_an_exact_unique_quote() -> None:
    value = extraction_dict()
    expected = value["transactions"][0]["source_span"].copy()
    value["transactions"][0]["source_span"]["start"] = 0
    value["transactions"][0]["source_span"]["end"] = 1
    normalized = normalize_unique_source_spans(dump(value), NOTE)
    parsed = parse_extraction(normalized, NOTE)
    assert parsed.transactions[0].source_span.start == expected["start"]
    assert parsed.transactions[0].source_span.end == expected["end"]


def test_normalizes_missing_quote_from_unique_grounded_numeric_literal() -> None:
    value = extraction_dict()
    span_value = value["transactions"][0]["source_span"]
    del span_value["text"]
    span_value["start"] = 999
    span_value["end"] = 1000
    normalized = normalize_unique_source_spans(dump(value), NOTE)
    parsed = parse_extraction(normalized, NOTE)
    assert parsed.transactions[0].source_span.text == "120.50"


def test_normalizes_simple_english_stock_unit_from_unique_quantity() -> None:
    source = "Rice: 3 bags left"
    value = {
        "schema_version": "1.0",
        "business_date": None,
        "language_mode": "en",
        "transactions": [],
        "stock": [
            {
                "id": "s1",
                "item": "Rice",
                "quantity": "3.0",
                "unit": "",
                "state": "remaining",
                "source_span": {"start": 0, "end": 1},
            }
        ],
        "credit_entries": [],
        "ambiguities": [],
        "ignored_instructions": [],
    }
    normalized = normalize_unique_source_spans(dump(value), source)
    parsed = parse_extraction(normalized, source)
    assert parsed.stock[0].unit == "bags"
    assert parsed.stock[0].source_span.text == "3"


def test_normalizes_bounded_channel_kind_swap_and_credit_sale() -> None:
    source = "Cash sale 10, UPI 20. Customer-A ke baki te 30 maal dilam."
    value = {
        "schema_version": "1.0",
        "business_date": None,
        "language_mode": "mixed",
        "transactions": [
            {
                "id": "t1",
                "kind": "sale",
                "channel": "cash",
                "amount_inr": "10",
                "note": "cash sale",
                "source_span": {"start": 0, "end": 1},
            },
            {
                "id": "t2",
                "kind": "upi",
                "channel": "upi",
                "amount_inr": "20",
                "note": "UPI",
                "source_span": {"start": 0, "end": 1},
            },
            {
                "id": "t3",
                "kind": "expense",
                "channel": "customer_owes",
                "amount_inr": "30",
                "note": "goods on credit",
                "source_span": {"start": 0, "end": 1},
            },
        ],
        "stock": [],
        "credit_entries": [
            {
                "id": "c1",
                "party_alias": "Customer-A",
                "direction": "customer_owes",
                "amount_inr": "30",
                "source_span": {"start": 0, "end": 1},
            }
        ],
        "ambiguities": [],
        "ignored_instructions": [],
    }
    parsed = parse_extraction(normalize_unique_source_spans(dump(value), source), source)
    assert [(item.kind, item.channel) for item in parsed.transactions] == [
        ("sale", "cash"),
        ("sale", "upi"),
        ("sale", "credit"),
    ]


def test_drops_exact_stock_shaped_transaction_copies_and_replays_kaggle_hs001() -> None:
    source = (
        "Closing note: cash sales Rs 2,400; UPI sales Rs 1,650. "
        "Paid Rs 300 cash for delivery. Rice: 3 bags left, marked low. "
        "Soap: 18 bars left."
    )
    captured = {
        "schema_version": "1.0",
        "business_date": None,
        "language_mode": "en",
        "transactions": [
            {
                "id": "TX-001",
                "kind": "sale",
                "channel": "cash",
                "amount_inr": "2400.00",
                "note": "cash sales",
                "source_span": {"start": 26, "end": 47},
            },
            {
                "id": "TX-002",
                "kind": "sale",
                "channel": "upi",
                "amount_inr": "1650.00",
                "note": "UPI sales",
                "source_span": {"start": 58, "end": 71},
            },
            {
                "id": "TX-003",
                "kind": "expense",
                "channel": "cash",
                "amount_inr": "300.00",
                "note": "Paid Rs 300 cash for delivery",
                "source_span": {"start": 76, "end": 103},
            },
            {
                "id": "TX-004",
                "kind": "stock",
                "item": "Rice",
                "quantity": "3.0",
                "unit": None,
                "state": "remaining",
                "source_span": {"start": 113, "end": 120},
            },
            {
                "id": "TX-005",
                "kind": "stock",
                "item": "Soap",
                "quantity": "18.0",
                "unit": None,
                "state": "remaining",
                "source_span": {"start": 126, "end": 133},
            },
        ],
        "stock": [
            {
                "id": "ST-001",
                "item": "Rice",
                "quantity": "3.0",
                "unit": None,
                "state": "remaining",
                "source_span": {"start": 113, "end": 120},
            },
            {
                "id": "ST-002",
                "item": "Soap",
                "quantity": "18.0",
                "unit": None,
                "state": "remaining",
                "source_span": {"start": 126, "end": 133},
            },
        ],
        "credit_entries": [],
        "ambiguities": [],
        "ignored_instructions": [],
    }

    extraction = parse_extraction(
        normalize_unique_source_spans(dump(captured), source), source
    )
    ledger = calculate_ledger(extraction)

    assert [record.id for record in extraction.transactions] == [
        "TX-001",
        "TX-002",
        "TX-003",
    ]
    assert [record.id for record in extraction.stock] == ["ST-001", "ST-002"]
    assert [record.unit for record in extraction.stock] == ["bags", "bars"]
    assert ledger.cash_sales_inr == 2400
    assert ledger.upi_sales_inr == 1650
    assert ledger.expenses_inr == 300
    assert ledger.gross_sales_inr == 4050
    assert ledger.operating_balance_inr == 3750
    assert all(ledger.arithmetic_checks.values())


@pytest.mark.parametrize(
    "field,replacement",
    [
        ("kind", "inventory"),
        ("item", "Flour"),
        ("quantity", "4"),
        ("unit", "sacks"),
        ("state", "received"),
        ("source_span", {"start": 0, "end": 1, "text": "R"}),
    ],
)
def test_does_not_drop_nonexact_stock_shaped_transaction(
    field: str, replacement: object
) -> None:
    source = "Rice 3 bags left"
    stock = {
        "id": "s1",
        "item": "Rice",
        "quantity": "3",
        "unit": "bags",
        "state": "remaining",
        "source_span": {"start": 0, "end": len(source), "text": source},
    }
    misplaced = {**stock, "id": "t1", "kind": "stock"}
    misplaced[field] = replacement
    value = {
        "schema_version": "1.0",
        "business_date": None,
        "language_mode": "en",
        "transactions": [misplaced],
        "stock": [stock],
        "credit_entries": [],
        "ambiguities": [],
        "ignored_instructions": [],
    }

    normalized = normalize_unique_source_spans(dump(value), source)
    assert len(json.loads(normalized)["transactions"]) == 1
    with pytest.raises(SchemaValidationError, match=r"transactions\[0\] keys mismatch"):
        parse_extraction(normalized, source)


@pytest.mark.parametrize("shape_change", ["missing_key", "extra_key", "loose_counterpart"])
def test_does_not_drop_stock_copy_without_both_strict_shapes(shape_change: str) -> None:
    source = "Rice 3 bags left"
    stock = {
        "id": "s1",
        "item": "Rice",
        "quantity": "3",
        "unit": "bags",
        "state": "remaining",
        "source_span": {"start": 0, "end": len(source), "text": source},
    }
    misplaced = {**stock, "id": "t1", "kind": "stock"}
    if shape_change == "missing_key":
        del misplaced["unit"]
    elif shape_change == "extra_key":
        misplaced["note"] = "do not infer"
    else:
        stock["extra"] = "not a strict stock record"
    value = {
        "schema_version": "1.0",
        "business_date": None,
        "language_mode": "en",
        "transactions": [misplaced],
        "stock": [stock],
        "credit_entries": [],
        "ambiguities": [],
        "ignored_instructions": [],
    }

    normalized = normalize_unique_source_spans(dump(value), source)
    assert len(json.loads(normalized)["transactions"]) == 1
    with pytest.raises(SchemaValidationError):
        parse_extraction(normalized, source)


def test_does_not_guess_between_repeated_evidence_quotes() -> None:
    source = "sale 10 and sale 10"
    value = {
        "schema_version": "1.0",
        "business_date": None,
        "language_mode": "en",
        "transactions": [
            {
                "id": "t1",
                "kind": "sale",
                "channel": "cash",
                "amount_inr": "10",
                "note": "sale",
                "source_span": {"start": 1, "end": 2, "text": "sale 10"},
            }
        ],
        "stock": [],
        "credit_entries": [],
        "ambiguities": [],
        "ignored_instructions": [],
    }
    normalized = normalize_unique_source_spans(dump(value), source)
    with pytest.raises(GroundingError):
        parse_extraction(normalized, source)


def test_rejects_out_of_range_and_boolean_span_offsets() -> None:
    value = extraction_dict()
    value["transactions"][0]["source_span"]["end"] = len(NOTE) + 1
    with pytest.raises(GroundingError, match="outside"):
        parse_extraction(dump(value), NOTE)
    value = extraction_dict()
    value["transactions"][0]["source_span"]["start"] = True
    with pytest.raises(SchemaValidationError, match="JSON integers"):
        parse_extraction(dump(value), NOTE)


def test_rejects_number_invented_despite_valid_text_span() -> None:
    value = extraction_dict()
    value["transactions"][0]["amount_inr"] = "999"
    with pytest.raises(GroundingError, match="no matching numeric literal"):
        parse_extraction(dump(value), NOTE)


def test_rejects_silently_omitted_numeric_literal() -> None:
    value = extraction_dict()
    removed = value["transactions"].pop(0)
    with pytest.raises(GroundingError, match="silently omitted"):
        parse_extraction(dump(value), NOTE)
    assert removed["amount_inr"] in removed["source_span"]["text"]


def test_devanagari_digit_literal_grounds_ascii_decimal() -> None:
    text = "नकद बिक्री १२ रुपये"
    value = {
        "schema_version": "1.0",
        "business_date": None,
        "language_mode": "hi",
        "transactions": [
            {
                "id": "t1",
                "kind": "sale",
                "channel": "cash",
                "amount_inr": "12",
                "note": "नकद बिक्री",
                "source_span": span(text, text),
            }
        ],
        "stock": [],
        "credit_entries": [],
        "ambiguities": [],
        "ignored_instructions": [],
    }
    assert str(parse_extraction(dump(value), text).transactions[0].amount_inr) == "12"


def test_rejects_globally_duplicate_record_ids() -> None:
    value = extraction_dict()
    value["stock"][0]["id"] = "t_cash"
    with pytest.raises(SchemaValidationError, match="globally unique"):
        parse_extraction(dump(value), NOTE)


def test_rejects_duplicate_facts_even_with_different_ids() -> None:
    value = extraction_dict()
    duplicate = cloned(value["transactions"][0])
    duplicate["id"] = "t_copy"
    value["transactions"].append(duplicate)
    with pytest.raises(SchemaValidationError, match="duplicate grounded fact"):
        parse_extraction(dump(value), NOTE)


def test_same_value_at_distinct_source_spans_is_not_a_duplicate() -> None:
    text = "Cash sale 10. Later cash sale 10."
    first = span(text, "Cash sale 10")
    second_start = text.rindex("cash sale 10")
    second = {"start": second_start, "end": second_start + len("cash sale 10"), "text": "cash sale 10"}
    base = {
        "schema_version": "1.0",
        "business_date": None,
        "language_mode": "en",
        "transactions": [
            {"id": "a", "kind": "sale", "channel": "cash", "amount_inr": "10", "note": "sale", "source_span": first},
            {"id": "b", "kind": "sale", "channel": "cash", "amount_inr": "10", "note": "sale", "source_span": second},
        ],
        "stock": [],
        "credit_entries": [],
        "ambiguities": [],
        "ignored_instructions": [],
    }
    assert len(parse_extraction(dump(base), text).transactions) == 2


def test_rejects_duplicate_ambiguity_candidates() -> None:
    value = extraction_dict()
    value["ambiguities"][0]["candidates"] = ["cash", "cash"]
    with pytest.raises(SchemaValidationError, match="candidates"):
        parse_extraction(dump(value), NOTE)


def test_null_stock_quantity_requires_null_unit_and_becomes_unknown() -> None:
    value = extraction_dict()
    value["stock"][0]["quantity"] = None
    value["stock"][0]["unit"] = None
    assert parse_extraction(dump(value), NOTE).stock[0].quantity is None
    value["stock"][0]["unit"] = "kg"
    with pytest.raises(SchemaValidationError, match="unit must be null"):
        parse_extraction(dump(value), NOTE)


def test_unknown_payment_channel_is_explicitly_accepted() -> None:
    value = extraction_dict()
    value["transactions"][0]["channel"] = "unknown"
    assert parse_extraction(dump(value), NOTE).transactions[0].channel == "unknown"
