from dataclasses import replace

from hisabsaathi import (
    build_receipt,
    calculate_ledger,
    parse_and_guard_actions,
    parse_extraction,
    verify_receipt,
)

from .builders import NOTE, action_json, extraction_json


def artifacts():
    extraction = parse_extraction(extraction_json(), NOTE)
    ledger = calculate_ledger(extraction)
    actions = parse_and_guard_actions(action_json(), extraction, ledger)
    return extraction, ledger, actions


def test_receipts_are_deterministic_and_content_addressed() -> None:
    extraction, ledger, actions = artifacts()
    first = build_receipt(
        note_text=NOTE,
        model_id="google/gemma-3-4b-it",
        extraction=extraction,
        ledger=ledger,
        actions=actions,
    )
    second = build_receipt(
        note_text=NOTE,
        model_id="google/gemma-3-4b-it",
        extraction=extraction,
        ledger=ledger,
        actions=actions,
    )
    assert first == second
    assert first.run_id == "hs_" + first.run_sha256[:20]
    assert verify_receipt(first, note_text=NOTE, extraction=extraction, ledger=ledger, actions=actions)


def test_note_or_model_change_changes_run_hash() -> None:
    extraction, ledger, actions = artifacts()
    common = dict(extraction=extraction, ledger=ledger, actions=actions)
    original = build_receipt(note_text=NOTE, model_id="gemma-a", **common)
    changed_note = build_receipt(note_text=NOTE + " ", model_id="gemma-a", **common)
    changed_model = build_receipt(note_text=NOTE, model_id="gemma-b", **common)
    assert len({original.run_sha256, changed_note.run_sha256, changed_model.run_sha256}) == 3


def test_receipt_verification_detects_tampering() -> None:
    extraction, ledger, actions = artifacts()
    receipt = build_receipt(
        note_text=NOTE,
        model_id="gemma",
        extraction=extraction,
        ledger=ledger,
        actions=actions,
    )
    tampered = replace(receipt, ledger_sha256="0" * 64)
    assert not verify_receipt(
        tampered,
        note_text=NOTE,
        extraction=extraction,
        ledger=ledger,
        actions=actions,
    )
