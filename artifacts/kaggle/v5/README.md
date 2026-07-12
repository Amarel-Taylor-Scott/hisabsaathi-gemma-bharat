# Kaggle v5 final execution packet

This is the downloaded, SHA-256-verified output of Kaggle kernel version 5. It
ran `google/gemma-3/transformers/gemma-3-4b-it/1` on CPU with internet disabled
and no alternate model or fixture fallback.

Both selected cases completed extraction generation, bounded normalization,
strict extraction validation, deterministic Decimal ledger construction,
action generation, numeric/citation guarding, and receipt generation. The
aggregate result is two of two pipeline passes and 58 of 66 selected checks.

HS-001 produced INR 4,050 gross sales, INR 300 expenses, INR 3,750 operating
balance, and five guarded cards. HS-003 produced INR 3,100 cash, INR 2,250 UPI,
INR 450 customer credit, INR 5,800 gross sales, and three guarded cards.

Failures remain material: both cases missed selected semantic/source-text or
low-stock checks; HS-001 also used the wrong language-mode label, HS-003 kept
imperfect stock labels, and one Bengali card mixed Bengali and Devanagari
characters. Two synthetic cases cannot establish field impact or broad
multilingual robustness.

The four notebook artifact hashes match the values embedded in
`hisabsaathi_run_receipt.json`. Outer downloaded-file hashes and the compact
summary are in `../../receipts/kaggle_push_v5.json`.
