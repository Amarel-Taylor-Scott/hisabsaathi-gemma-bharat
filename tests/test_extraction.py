import json

import pytest

from hisabsaathi import GroundingError, SchemaValidationError, parse_extraction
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
