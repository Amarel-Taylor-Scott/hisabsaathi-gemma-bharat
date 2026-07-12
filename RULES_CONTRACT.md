# Rules contract

Snapshot time: 2026-07-12 00:30 EDT

Official surfaces:

- Competition: https://www.kaggle.com/competitions/gemma-for-bharat-gd-go-c-jis-university-2026
- Overview: https://www.kaggle.com/competitions/gemma-for-bharat-gd-go-c-jis-university-2026/overview
- Rules: https://www.kaggle.com/competitions/gemma-for-bharat-gd-go-c-jis-university-2026/rules

Submission deadline: 2026-07-13 10:00 IST / 2026-07-13 00:30 EDT.

This build targets:

- Track: Build With Gemma
- Focus area: Productivity and Daily Life
- Executed model: `google/gemma-3/transformers/gemma-3-4b-it/1`, loaded as
  `Gemma3ForConditionalGeneration` with `torch_dtype="auto"` on an offline
  Kaggle CPU notebook. The downloaded, hash-verified v5 packet records 2/2
  pipeline passes, 58/66 selected checks (29/33 per case), and 1,481.381713
  seconds total wall time. These are two synthetic-case results only, not field,
  robustness, multilingual-generalization, or impact evidence.
- Known v5 failures: HS-001 failed `language_mode`,
  `transactions_semantic_multiset`, `stock_semantic_multiset`, and
  `ledger.low_stock_items`; HS-003 failed `transactions_semantic_multiset`,
  `stock_semantic_multiset`, `credit_entries_semantic_multiset`, and
  `ledger.low_stock_items`. HS-003 also produced one Bengali card containing
  mixed Bengali and Devanagari characters.
- Evidence separation: Kaggle v4's HS-001 strict-validation failure remains a
  historical failure. Its post-hoc normalizer replay is not a new model or
  platform run. Local 4B probes and the failed Kaggle 1B baseline also remain
  separately labeled.
- Required deliverables: working demo, public code/notebook, Kaggle writeup,
  cover image, public or unlisted YouTube video of at most three minutes, and a
  public project link.
- Writeup limit: 1,500 words.
- Core constraint: Gemma must perform the central semantic inference; a
  proprietary model may not substitute for it.
- Prior-work constraint: substantial project work must not predate the formal
  24-hour build window.
- Project license: MIT License. Gemma and third-party dependencies remain under
  their own terms.

Operator declaration recorded 2026-07-12: the participant confirmed that they
satisfy the event's student-eligibility requirement. This records the user's
declaration; it is not independent eligibility verification.
