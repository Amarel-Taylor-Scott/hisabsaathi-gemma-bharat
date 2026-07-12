import json

import pytest

from hisabsaathi import (
    NumericInventionError,
    SchemaValidationError,
    calculate_ledger,
    parse_and_guard_actions,
    parse_extraction,
)
from hisabsaathi.actions import normalize_action_references

from .builders import NOTE, action_dict, action_json, cloned, extraction_json


def dump(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def evidence():
    extraction = parse_extraction(extraction_json(), NOTE)
    return extraction, calculate_ledger(extraction)


def test_valid_grounded_action_cards() -> None:
    extraction, ledger = evidence()
    result = parse_and_guard_actions(action_json(), extraction, ledger)
    assert [card.id for card in result.cards] == ["a_collect", "a_balance", "a_reorder"]


@pytest.mark.parametrize("claim", ["46", "₹999", "-45", "10%"])
def test_rejects_numeric_hallucinations_and_percentages(claim: str) -> None:
    value = action_dict()
    value["cards"][0]["title"] = f"Collect {claim} from Rani"
    extraction, ledger = evidence()
    with pytest.raises(NumericInventionError):
        parse_and_guard_actions(dump(value), extraction, ledger)


def test_numeric_claim_without_value_ref_is_rejected() -> None:
    value = action_dict()
    value["cards"][0]["value_refs"] = []
    extraction, ledger = evidence()
    with pytest.raises(NumericInventionError):
        parse_and_guard_actions(dump(value), extraction, ledger)


def test_unused_value_ref_is_rejected() -> None:
    value = action_dict()
    value["cards"][2]["value_refs"] = ["fact:s_sugar.quantity"]
    extraction, ledger = evidence()
    with pytest.raises(SchemaValidationError, match="unused value_refs"):
        parse_and_guard_actions(dump(value), extraction, ledger)


def test_unknown_and_uncited_fact_references_are_rejected() -> None:
    extraction, ledger = evidence()
    value = action_dict()
    value["cards"][0]["fact_ids"] = ["missing"]
    with pytest.raises(SchemaValidationError, match="unknown fact"):
        parse_and_guard_actions(dump(value), extraction, ledger)
    value = action_dict()
    value["cards"][0]["fact_ids"] = ["t_cash"]
    with pytest.raises(SchemaValidationError, match="requires"):
        parse_and_guard_actions(dump(value), extraction, ledger)


def test_unknown_ledger_reference_is_rejected() -> None:
    value = action_dict()
    value["cards"][1]["value_refs"] = ["ledger:invented_total_inr"]
    extraction, ledger = evidence()
    with pytest.raises(SchemaValidationError, match="unknown ledger"):
        parse_and_guard_actions(dump(value), extraction, ledger)


def test_non_numeric_card_still_requires_grounded_fact() -> None:
    value = action_dict()
    value["cards"][2]["fact_ids"] = []
    extraction, ledger = evidence()
    with pytest.raises(SchemaValidationError, match="at least one"):
        parse_and_guard_actions(dump(value), extraction, ledger)


def test_duplicate_card_ids_and_semantic_duplicates_are_rejected() -> None:
    extraction, ledger = evidence()
    value = action_dict()
    copy = cloned(value["cards"][2])
    value["cards"].append(copy)
    with pytest.raises(SchemaValidationError, match="ids must be unique"):
        parse_and_guard_actions(dump(value), extraction, ledger)
    value = action_dict()
    copy = cloned(value["cards"][2])
    copy["id"] = "different"
    value["cards"].append(copy)
    with pytest.raises(SchemaValidationError, match="duplicate action"):
        parse_and_guard_actions(dump(value), extraction, ledger)


def test_action_schema_is_closed_to_extra_fields() -> None:
    value = action_dict()
    value["cards"][0]["advice_source"] = "model"
    extraction, ledger = evidence()
    with pytest.raises(SchemaValidationError, match="extra"):
        parse_and_guard_actions(dump(value), extraction, ledger)


def test_devanagari_numeric_claim_can_cite_grounded_quantity() -> None:
    value = action_dict()
    value["cards"] = [
        {
            "id": "stock",
            "title": "चीनी २ kg बची",
            "body": "Reorder requested.",
            "priority": "high",
            "fact_ids": ["s_sugar"],
            "value_refs": ["fact:s_sugar.quantity"],
        }
    ]
    extraction, ledger = evidence()
    assert parse_and_guard_actions(dump(value), extraction, ledger).cards[0].id == "stock"


def test_normalizer_attaches_only_already_cited_numeric_fact_references() -> None:
    extraction, ledger = evidence()
    value = action_dict()
    value["cards"][0]["value_refs"] = []
    normalized = normalize_action_references(dump(value), extraction, ledger)
    parsed = parse_and_guard_actions(normalized, extraction, ledger)
    assert parsed.cards[0].value_refs == ("fact:c_rani.amount_inr",)


def test_normalizer_replaces_malformed_value_reference_items() -> None:
    extraction, ledger = evidence()
    value = action_dict()
    value["cards"][0]["value_refs"] = [{"fact": "c_rani", "field": "amount_inr"}]
    normalized = normalize_action_references(dump(value), extraction, ledger)
    parsed = parse_and_guard_actions(normalized, extraction, ledger)
    assert parsed.cards[0].value_refs == ("fact:c_rani.amount_inr",)


def test_normalizer_discards_card_with_no_grounded_fact() -> None:
    extraction, ledger = evidence()
    value = action_dict()
    value["cards"].append(
        {
            "id": "unsupported",
            "title": "Unknown channel sales are 0",
            "body": "No source fact was cited.",
            "priority": "low",
            "fact_ids": [],
            "value_refs": [],
        }
    )
    normalized = normalize_action_references(dump(value), extraction, ledger)
    assert "unsupported" not in {card.id for card in parse_and_guard_actions(normalized, extraction, ledger).cards}


def test_normalizer_removes_visible_machine_reference_and_unknown_fact_card() -> None:
    extraction, ledger = evidence()
    value = action_dict()
    value["cards"][0]["body"] += " fact:<c_rani>.amount_inr"
    value["cards"][0]["value_refs"] = []
    value["cards"].append(
        {
            "id": "unknown",
            "title": "Question",
            "body": "No grounded record",
            "priority": "medium",
            "fact_ids": ["unknown_channel_expenses_inr"],
            "value_refs": [],
        }
    )
    normalized = normalize_action_references(dump(value), extraction, ledger)
    parsed = parse_and_guard_actions(normalized, extraction, ledger)
    assert "fact:" not in parsed.cards[0].body
    assert "unknown" not in {card.id for card in parsed.cards}
