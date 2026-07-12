from decimal import Decimal
import json

import pytest

from hisabsaathi import calculate_ledger, parse_extraction

from .builders import NOTE, extraction_dict, extraction_json


def ledger():
    return calculate_ledger(parse_extraction(extraction_json(), NOTE))


def test_exact_decimal_sales_and_outflows() -> None:
    result = ledger()
    assert result.cash_sales_inr == Decimal("120.50")
    assert result.upi_sales_inr == Decimal("80")
    assert result.credit_sales_inr == Decimal("45")
    assert result.gross_sales_inr == Decimal("245.50")
    assert result.purchases_inr == Decimal("30")
    assert result.expenses_inr == Decimal("10")
    assert result.operating_balance_inr == Decimal("205.50")


def test_cash_and_receipt_metrics_do_not_treat_credit_as_cash() -> None:
    result = ledger()
    assert result.net_cash_change_inr == Decimal("90.50")
    assert result.recorded_receipts_inr == Decimal("200.50")
    assert result.known_customer_credit_inr == Decimal("45")
    assert result.known_shop_credit_inr == Decimal("0")


def test_stock_reorder_and_unknown_notes_are_preserved() -> None:
    result = ledger()
    assert result.low_stock_items == ("चीनी",)
    assert result.reorder_notes == ("Reorder चीनी; recorded quantity 2 kg",)
    assert result.stock_notes[0]["fact_id"] == "s_sugar"
    assert result.unknowns == (
        "u_channel:transaction.channel:two channels are written",
    )


def test_every_arithmetic_invariant_is_true() -> None:
    result = ledger()
    assert len(result.arithmetic_checks) == 5
    assert all(result.arithmetic_checks.values())


def test_ledger_serialization_never_emits_float() -> None:
    result = ledger().to_dict()
    assert result["cash_sales_inr"] == "120.5"
    assert result["operating_balance_inr"] == "205.5"
    assert not any(isinstance(value, float) for value in result.values())


def test_unknown_channel_is_separated_and_reported() -> None:
    value = extraction_dict()
    value["transactions"][0]["channel"] = "unknown"
    extraction = parse_extraction(json.dumps(value, ensure_ascii=False, separators=(",", ":")), NOTE)
    result = calculate_ledger(extraction)
    assert result.cash_sales_inr == Decimal("0")
    assert result.unknown_channel_sales_inr == Decimal("120.50")
    assert "t_cash:unknown payment channel for sale" in result.unknowns


def test_nested_ledger_evidence_is_read_only() -> None:
    result = ledger()
    with pytest.raises(TypeError):
        result.stock_notes[0]["item"] = "changed"  # type: ignore[index]
    with pytest.raises(TypeError):
        result.arithmetic_checks["gross_sales_equals_channels"] = False  # type: ignore[index]
