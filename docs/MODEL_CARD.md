# HisabSaathi model card

## System, not a new foundation model

HisabSaathi is an application around an existing open-weight Gemma checkpoint.
It does not fine-tune or claim ownership of Gemma.

## Primary model

- Family: Gemma 3
- Variant: 4B instruction-tuned
- Exact Kaggle attachment: `google/gemma-3/transformers/gemma-3-4b-it/1`
- Executed environment: Kaggle Notebook v5, offline CPU
- Load dtype: `torch_dtype="auto"`
- Product roles: mixed-language semantic compilation and evidence-citing
  action-card rendering
- Current result state: downloaded and hash-verified Kaggle v5 receipt; 2/2
  selected pipelines passed and 58/66 selected checks passed

Google's official [Gemma 3 model card](https://ai.google.dev/gemma/docs/core/model_card_3)
describes the family as open-weight, multilingual, and available in multiple
sizes. Those family-level properties motivate this test; they do not establish
HisabSaathi's Bengali, Banglish, Hinglish, or ledger accuracy.

## Why 4B

Kaggle GPU quota was unavailable during the formal build window, so this remains
an offline CPU design. The smaller 1B route was tried first. Its completed
Kaggle v3 run attempted three cases but achieved zero pipeline passes: two
extraction generations returned, one generation failed, and zero extractions
passed canonical validation. The [1B platform receipt](../artifacts/receipts/kaggle_push_v3.json)
is a measured failed baseline, not an inference about all 1B use cases.

A local 4B probe then completed the canonical HS-001 pipeline in 59.532 seconds.
The [local receipt](../artifacts/receipts/local_gemma3_4b_hs001_summary.json) proves that
this checkpoint can load and finish that case in the recorded local environment.
It is not a Kaggle receipt or a full correctness result: the extraction omitted
the expected rice reorder record. That evidence supported selecting 4B for the
platform run; it is not pooled with the platform result.

A second captured local 4B extraction for HS-003 passed the bounded normalizer
and produced the correct financial ledger: cash INR 3,100, UPI INR 2,250,
credit INR 450, and gross sales INR 5,800. Its stock labels remained imperfect.
This capture informed the two-case Kaggle selection but is not itself a Kaggle
or full semantic-gold result.

## Measured Kaggle v5 result

The exact attachment `google/gemma-3/transformers/gemma-3-4b-it/1` loaded as
`Gemma3ForConditionalGeneration` with `torch_dtype="auto"` and completed both
selected synthetic cases on offline CPU. Total wall time was 1,481.381713
seconds. Both canonical pipelines passed; selected-check agreement was 58/66,
or 29/33 for each case.

- HS-001 ledger: INR 2,400 cash sales, INR 1,650 UPI sales, INR 300 expenses,
  INR 4,050 gross sales, and INR 3,750 operating balance. Five cards covered
  rice stock, soap stock, cash sales, UPI sales, and cash expenses. Failures:
  `language_mode`, `transactions_semantic_multiset`,
  `stock_semantic_multiset`, and `ledger.low_stock_items`.
- HS-003 ledger: INR 3,100 cash, INR 2,250 UPI, INR 450 credit, INR 5,800 gross
  sales, and INR 450 known customer credit. Three cards covered cash, UPI, and
  credit. Failures: `transactions_semantic_multiset`,
  `stock_semantic_multiset`, `credit_entries_semantic_multiset`, and
  `ledger.low_stock_items`. Stock labels/states were incorrect, and the first
  Bengali card mixed Bengali and Devanagari characters (`নकद`).

Pipeline pass includes the disclosed bounded deterministic normalizers; it is
not a claim that raw model output matched all gold semantics. This result covers
only two builder-authored synthetic notes and does not establish field quality,
robustness, injection resistance, multilingual generalization, or impact.

Kaggle v4 is retained as historical evidence: HS-001 failed strict validation
after duplicate stock-shaped records. A later post-hoc replay of that same
captured generation under the exact-duplicate rule is normalizer evidence, not
a new model/Kaggle run and not a rewrite of v4.

## Deterministic normalization after Gemma

Each model stage remains single-pass. The runner isolates one balanced JSON
object, and generation events retain that pre-normalization runner JSON. A
deterministic extraction pass may remove only a duplicate stock-shaped
transaction backed by an already-present strict stock record, or repair unique
literal evidence: exact quote offsets, one same-value numeric literal, a simple
adjacent English stock unit, or bounded transaction enums supported by a
matching credit direction or explicit local cue. The duplicate must match every
stock field except `id`; near-matches remain failures. A deterministic action pass may derive numeric references
only from already cited facts, drop cards with absent/unknown facts, and strip
recognized visible machine references.

No fixture answer, expected ledger, or gold check enters either pass. This is
not a second model retry or a substitute semantic engine. Missing and
paraphrased evidence, repeated matches, ambiguous units, and unsupported enum
meanings remain failures or unknowns.

## Intended inputs

- one short synthetic or privacy-reviewed daily kirana note;
- Bangla script, Banglish, Hinglish, English, or a mixture;
- explicit cash, UPI, credit, purchase, expense, and stock statements; and
- optional language hints for extraction plus a requested action-card language.

## Intended outputs

- strict JSON candidate facts with exact source spans;
- deterministic verification errors and computed metrics;
- unresolved questions; and
- concise requested-language action cards grounded in verified values.

## Out of scope

- bookkeeping or statutory accounting;
- tax, legal, lending, or investment advice;
- credit scoring or collection pressure;
- autonomous purchases, messages, payments, or record mutation;
- OCR, speech recognition, or receipt-image understanding in this version;
- storage of real customer identities; and
- claims about profit, demand forecasts, or business outcomes.

## Known and expected limitations

- 4B may still produce malformed JSON, invalid spans, or omitted facts.
- Bengali numerals and romanized regional language may be inconsistently parsed.
- `baki` and `udhaar` can remain semantically ambiguous without more context.
- A deterministic verifier catches arithmetic and schema failures, not every
  semantic misclassification.
- Source grounding cannot stop an instruction-sourced number from being
  misclassified as a transaction, or detect a phrase Gemma omits entirely.
- The bounded normalizer can remove an exact redundant copy or repair
  representation defects, not semantic
  omissions, ambiguous evidence, or paraphrases.
- Localized prose can be unnatural or mix scripts.
- Requested output language is prompt-constrained but not deterministically
  classified after generation.
- Some model-authored strings remain in the safe evidence projection, although
  source spans, transaction notes, ambiguity reasons, and ignored-instruction
  text are removed.
- The action parser blocks unsupported numerals, not every misleading
  nonnumeric statement.
- An empty action-card array is schema-valid; evaluation must score missing
  required coverage as a failure.
- Synthetic fixtures are small and authored by the builders; they cannot prove
  field generalization, accessibility, user trust, or impact.
- CPU inference is slow in the measured platform route: Kaggle v5 took
  1,481.381713 seconds for model load plus two selected pipelines. Per-case
  totals were 738.885101 seconds for HS-001 and 705.300887 seconds for HS-003.

## Safety design

- raw notes are untrusted data;
- strict schema and no extra keys;
- raw runner JSON retained in generation events before bounded deterministic
  normalization;
- exact `Decimal` calculations outside the model;
- source-span traceability;
- ambiguity represented explicitly;
- exact output-language allowlist: `English`, `বাংলা`, or `हिन्दी`;
- no external tools or mutating actions;
- sanitized downstream evidence excludes the raw note, source spans,
  transaction notes, ambiguity reasons, and ignored-instruction text;
- amounts in prose checked against the verified packet; and
- aliases/no real PII in public evaluation.

## Evaluation

The frozen suite contains twelve cases across ordinary, multilingual,
arithmetic, ambiguity, and injection conditions. Metrics and claim gates are in
[`EVALUATION_PROTOCOL.md`](EVALUATION_PROTOCOL.md). Kaggle v5 executed only
HS-001 and HS-003; the other ten fixtures, including both injection cases, were
not run. Local HS-001, local HS-003, Kaggle v4, and the failed Kaggle 1B baseline
remain separately labeled evidence states.

## Licensing and attribution

HisabSaathi code and original project documentation use the MIT License. Gemma
weights and associated materials remain subject to Google's applicable terms.
Competition requirements are on the official [Gemma for Bharat page](https://www.kaggle.com/competitions/gemma-for-bharat-gd-go-c-jis-university-2026).
