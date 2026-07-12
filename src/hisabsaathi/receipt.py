"""Content-addressed receipts for reproducible pipeline runs."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from .jsonio import canonical_json
from .models import ActionCards, Extraction, Ledger, RunReceipt

RECEIPT_VERSION = "1.0"
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")


def sha256_text(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("sha256_text expects str")
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_canonical(value: Any) -> str:
    return sha256_text(canonical_json(value))


def build_receipt(
    *,
    note_text: str,
    model_id: str,
    extraction: Extraction,
    ledger: Ledger,
    actions: ActionCards,
) -> RunReceipt:
    """Build a receipt whose run ID is entirely derived from content."""

    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    components = {
        "receipt_version": RECEIPT_VERSION,
        "model_id": model_id,
        "note_sha256": sha256_text(note_text),
        "extraction_sha256": sha256_canonical(extraction.to_dict()),
        "ledger_sha256": sha256_canonical(ledger.to_dict()),
        "actions_sha256": sha256_canonical(actions.to_dict()),
    }
    run_sha256 = sha256_canonical(components)
    return RunReceipt(
        **components,
        run_sha256=run_sha256,
        run_id=f"hs_{run_sha256[:20]}",
    )


def verify_receipt(
    receipt: RunReceipt,
    *,
    note_text: str,
    extraction: Extraction,
    ledger: Ledger,
    actions: ActionCards,
) -> bool:
    """Return True only if every receipt digest reconstructs exactly."""

    if not all(
        _SHA256_RE.fullmatch(value)
        for value in (
            receipt.note_sha256,
            receipt.extraction_sha256,
            receipt.ledger_sha256,
            receipt.actions_sha256,
            receipt.run_sha256,
        )
    ):
        return False
    expected = build_receipt(
        note_text=note_text,
        model_id=receipt.model_id,
        extraction=extraction,
        ledger=ledger,
        actions=actions,
    )
    return expected == receipt
