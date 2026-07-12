# Architecture

## Product contract

HisabSaathi compiles one untrusted daily shop note into three artifacts:

1. a strict, evidence-linked ledger packet for inspection; and
2. short action cards whose facts and numeric claims cite validated fields; and
3. a content-addressed receipt over the note and accepted outputs.

It does not update a database or infer profit, tax, creditworthiness, legal
obligations, or a purchase order.

## Components

### 1. Input envelope

The input contains the free-form note and a requested output language. Public
demos use synthetic shop and party aliases only. The note is explicitly marked
as untrusted data before it reaches the model.

### 2. Gemma semantic compiler

Primary model required for execution:
`google/gemma-3/transformers/gemma-3-4b-it/1`.

Gemma receives a closed schema and converts mixed-language prose into:

- transactions with stable IDs, a kind (`sale`, `purchase`, or `expense`), a
  payment channel, decimal-string rupee amount, note, and exact source span;
- stock observations with quantity/unit/state and source span;
- credit entries with direction, party alias, amount, and source span;
- ambiguities with schema-constrained candidate strings and source spans; and
- ignored-instruction records for text that attempts to control the system.

Strict JSON is required and extra keys are rejected. A malformed response is a
visible failed extraction, not permission to invent a fallback ledger.

### 3. Single-pass deterministic normalizer

The runner isolates one balanced outer JSON object from Gemma's decoded text.
No object, an incomplete object, or multiple object-looking payloads fail. The
notebook records that runner-returned JSON in its generation event before the
extraction/action normalizers change it.

The extraction normalizer performs only bounded evidence recovery:

- drop a transaction-array object only when its exact keys are the stock schema
  plus `kind="stock"` and every stock field except `id` is JSON-equal to an
  already-present strict stock record; the object is not moved or retyped;
- if model-quoted span text appears exactly once, recompute its zero-based,
  end-exclusive offsets;
- if span text is missing, use an amount/quantity only when exactly one numeric
  literal in the note has the same normalized Decimal value;
- after that unique stock quantity, fill only a simple adjacent English unit
  matched by the bounded lexical pattern;
- when an invalid transaction channel has a same-amount credit entry with an
  explicit `customer_owes` or `shop_owes` direction, set channel `credit` and
  the corresponding sale/purchase kind; otherwise repair only an invalid kind
  from a bounded local sale/purchase/expense cue.

The action normalizer derives `value_refs` only by matching card numerals to
numeric fields of facts already listed in that card's `fact_ids`. It drops cards
whose fact IDs are absent, empty, or unknown, and removes recognized visible
machine references from owner-facing text. A well-formed but unsupported
reference is not silently replaced; the strict action guard rejects it.

This is deterministic single-pass post-processing, not another Gemma call. The
exact duplicate test runs before the other repairs, so later offset or unit
recovery cannot make a near-match eligible. Prompts, fixture gold, expected
metrics, and later evaluation outcomes do not
enter it. Missing facts, paraphrased evidence, repeated matching quotes or
numbers, ambiguous units, and unsupported enums remain unrepaired and reach a
visible strict failure or explicit unknown.

### 4. Deterministic verifier

The verifier treats model fields as candidates, not truth. It checks:

- schema and enum membership;
- decimal-string parsing with exact `Decimal` arithmetic;
- source spans against the original note;
- nonnegative amounts and quantities;
- globally unique record IDs and duplicate grounded facts; and
- exact-key rejection for unsupported fields.

It computes sales, purchases, and expenses by channel; gross sales; recorded
cash-plus-UPI sales receipts; net known cash change; operating balance; known
customer/shop credit; stock/reorder notes; explicit unknowns; and five arithmetic
identities. Computed values never come from a model-authored total.

The current schema has no dedicated stated-total, refund subtype, old-credit
collection, completeness flag, or inventory-reconciliation check. A refund can
only be preserved as an expense outflow. A conflicting stated total or explicit
old-credit collection must remain an ambiguity. Received, sold, and remaining
stock can be retained as observations, but the verifier does not reconcile an
opening balance. These are visible prototype limitations, not hidden features.

`operating_balance_inr` is only a bounded arithmetic view of recorded flows. It
is not accounting profit, cash-on-hand, bank balance, or taxable income.

### 5. Verified packet

The second model call receives a purpose-built evidence projection plus the
deterministic ledger. The projection removes the full raw note, every source
span, transaction notes, ambiguity reasons, and ignored-instruction text. It
retains record IDs and typed facts needed for citations, ambiguity
candidates, and ignored-instruction IDs. This materially narrows the injection
surface without claiming complete prompt-injection immunity.

### 6. Gemma action-card renderer

Gemma renders up to twelve concise cards with an ID, title, body, priority,
grounded fact IDs, and numeric value references. Each card must cite at least one
existing fact. Every numeral in its title or body must resolve to a cited fact
amount/quantity or a deterministic ledger metric. Unsupported numerals,
duplicate cards, unknown references, and extra keys are rejected.
The action prompt also requires one question card for every ambiguity and a
partial-total label whenever the ledger contains unknowns.

The renderer cannot call tools, place orders, send messages, or alter records.
The current deterministic gate does **not** semantically detect every unsafe or
misleading nonnumeric sentence, so those two prose requirements are evaluated
separately. The exact output-language allowlist is `English`, `বাংলা`, and
`हिन्दी`; any other label is rejected before prompting. The selected label is
sent only to the action request, which instructs Gemma to use it for card titles
and bodies. Script/language adherence remains an evaluation target rather than
a deterministically enforced guarantee. The parser also permits an empty card
array; the evaluator must treat missing required question/action coverage as a
failure.

### 7. Receipts and run report

The implemented per-note receipt is content-addressed. It records the receipt
version and model ID; SHA-256 hashes of the note, validated extraction,
deterministic ledger, and accepted cards; a combined run hash; and a derived run
ID. Its verifier reconstructs those hashes to detect tampering.

The Kaggle v5 evaluation report records the resolved model path, runtime/device,
prompt and fixture hashes, validation states, latency, generation parameters,
dependency versions, and aggregate numerators and denominators. Its downloaded
artifact hashes reconcile with the run receipt. Public reports use only the two
synthetic notes; raw customer text and secrets must not be copied into a public
report.

## Sequence

```text
Owner -> Input envelope: mixed-language note
Input envelope -> Gemma 4B: compile to strict JSON
Gemma 4B -> Runner: isolated outer JSON + raw generation event
Runner -> Normalizer: bounded literal/span/enum repair
Normalizer -> Verifier: candidate facts + exact source spans
Verifier -> Verifier: schema, grounding, Decimal ledger, unknowns
Verifier -> Gemma 4B: verified packet only
Gemma 4B -> Action normalizer: cited-fact refs; drop unsupported cards
Action normalizer -> Output gate: strict localized action cards
Output gate -> Owner: accepted cards + requested questions + receipt ID
```

## Why Gemma is primary

The product's central difficulty is semantic: `baki`, `udhaar`, `কম`, channel
names, Bengali numerals, and code switching must be mapped to the correct ledger
roles. Rules cannot enumerate that language surface. Gemma performs both this
semantic compilation and evidence-citing card generation. Deterministic code deliberately
does only what language models should not do unsupervised: exact arithmetic and
authority control.

No GPT, Claude, Gemini API, or other proprietary inference service participates
in the product runtime. Coding assistants may help author code as allowed by the
competition, but they are not an inference dependency.

## Runtime choice and measured execution

The Kaggle GPU quota was unavailable during the official build window, so v5
executed on offline CPU with `google/gemma-3/transformers/gemma-3-4b-it/1`,
`Gemma3ForConditionalGeneration`, and `torch_dtype="auto"`. The run completed in
1,481.381713 seconds. Both selected synthetic cases passed the canonical
pipeline, but only 58/66 selected checks passed (29/33 for each case).

HS-001's verified ledger recorded INR 2,400 cash sales, INR 1,650 UPI sales,
INR 300 expenses, INR 4,050 gross sales, and INR 3,750 operating balance. Its
five cards covered rice stock, soap stock, cash sales, UPI sales, and expenses.
It failed `language_mode`, `transactions_semantic_multiset`,
`stock_semantic_multiset`, and `ledger.low_stock_items`.

HS-003 recorded INR 3,100 cash, INR 2,250 UPI, INR 450 credit, INR 5,800 gross
sales, and INR 450 known customer credit. Its three cards covered cash, UPI,
and credit. It failed `transactions_semantic_multiset`,
`stock_semantic_multiset`, `credit_entries_semantic_multiset`, and
`ledger.low_stock_items`; the first Bengali card also mixed Bengali and
Devanagari characters (`নकद`).

The completed Kaggle 1B run remains a separate zero-pass baseline, and local 4B
probes remain local. Kaggle v4 remains a 1/2 pipeline run: HS-001 failed strict
validation after duplicate stock-shaped transactions. Replaying that captured
generation through the later exact-duplicate normalizer is post-hoc normalizer
evidence, not a new platform result and not a rewrite of v4.

## Evidence boundary

The v5 receipt proves one hash-verified Kaggle execution over two selected
synthetic cases: 2/2 canonical pipeline passes, 58/66 selected checks, and the
recorded runtime and outputs above. It does not prove raw model correctness—the
canonical pipeline includes the disclosed deterministic normalizer—and it does
not establish robustness, injection resistance, broad multilingual quality,
field reliability, or user impact. The other ten frozen fixtures were not
executed. Source grounding proves that a number occurs in a cited span; it
cannot prove that Gemma assigned the span the correct semantic role or noticed
every phrase.
