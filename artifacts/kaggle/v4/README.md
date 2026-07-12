# Kaggle v4 execution packet

This directory is the downloaded output of private Kaggle kernel version 4,
executed on CPU with internet disabled and the pinned model
`google/gemma-3/transformers/gemma-3-4b-it/1`.

The run attempted frozen cases `HS-001` and `HS-003`. One pipeline passed and
one failed. `HS-003` completed both Gemma calls, strict validation, Decimal
ledger generation, action-card guarding, and receipt generation; it passed 29
of 33 selected checks. `HS-001` failed strict extraction validation because
Gemma emitted stock-shaped records inside both `transactions` and `stock`. No
fixture result or local result replaced that failure.

The SHA-256 values of the four notebook artifacts match the values embedded in
`hisabsaathi_run_receipt.json`. The outer downloaded-file hashes and a compact
result summary are recorded in `../../receipts/kaggle_push_v4.json`.

This packet is retained even if a later kernel version improves the failure. It
is historical platform evidence, not the final claimed result.
