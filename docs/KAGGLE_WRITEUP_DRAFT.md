# HisabSaathi: Turn a Kirana Closing Note into Checked Next Steps

## Subtitle

A small offline Gemma compiler for mixed Bangla, Banglish, Hinglish, and English
sales, UPI, credit, expense, and stock notes.

## Focus area

Productivity and Daily Life

## The problem

Our user is specific: a small kirana owner in Kolkata who closes the shop with a
short note, not a clean spreadsheet. A single line may mix Bengali script,
English payment terms, romanized speech, cash, UPI, customer credit, expenses,
and stock reminders:

> আজ cash 1250 + UPI 1750 + baki sale 500 = total sale 3500. Tea 8 box আছে,
> sugar মাত্র 2 bag তাই sugar কম।

The difficulty is not adding three numbers. It is first deciding what each
phrase means without changing the owner's numbers. A generic chat answer can be
polished and still be wrong. Traditional forms require the owner to translate
their own language into software fields before the software becomes useful.

## What HisabSaathi does

HisabSaathi treats the note as a compilation task. Its contract produces:

1. source-linked ledger facts;
2. exact, independently recomputed metrics;
3. questions for missing or ambiguous fields; and
4. short action cards in a requested language whose numeric claims cite checked
   evidence.

Profit claims, tax or lending advice, orders, customer contact, and silent
correction are out of scope. No tool can perform those actions. The action
prompt forbids overclaim, while a planned semantic evaluator—not the current
numeric gate—must catch unsafe nonnumeric prose.

## Architecture

```text
mixed-language note
    -> Gemma semantic compiler
    -> isolated runner JSON retained in generation event
    -> bounded deterministic normalization
    -> strict schema/source checks + Decimal ledger
    -> verified packet
    -> Gemma evidence-citing action cards
    -> owner review + evidence receipt
```

The note is untrusted data. Transactions use a closed type system; amounts are
decimal strings; stock, credit, ambiguity, and ignored-instruction records point
back to exact character spans. Extra keys are rejected. Deterministic code—not
the model—computes channel sales, purchases, expenses, known cash change,
recorded cash-plus-UPI sales receipts, credit, operating balance, stock/reorder
notes, unknowns, and arithmetic identities.

Normalization is a single deterministic pass, not another model attempt. The
runner isolates one outer JSON object. Code can then fix an exact quote's
offsets when it occurs once, remove a strictly stock-shaped transaction copy
only when all stock fields except its ID exactly equal an already-present stock
record, recover a missing span from one equal numeric literal, fill a simple
adjacent English stock unit, and repair transaction enums only from a matching
explicit credit direction or bounded local cue. No fact is moved or created. For cards,
it derives numeric references only from already cited facts, drops cards with
missing/unknown facts, and removes visible machine references. The raw runner
JSON is retained in generation events. Fixture answers and expected metrics
never enter this pass; repeated, missing, ambiguous, or paraphrased evidence
still fails strict validation.

The second model call receives a sanitized projection of the validated
extraction plus the deterministic ledger. It excludes the raw note, all source
spans, transaction notes, ambiguity reasons, and ignored-instruction text. The
requested output language is sent only to this stage. This narrows the injection
surface without claiming immunity. Every numeral in an accepted action card
must resolve to a cited fact or ledger value.

## Why Gemma 3 4B IT

Gemma is the primary inference engine. Rules cannot reliably enumerate how
`baki`, `udhaar`, Bengali numerals, English payment rails, and romanized speech
combine. Gemma performs that semantic compilation and evidence-citing card
generation. Without it, the core product does not work.

The exact checkpoint required for the attached-model run is
`google/gemma-3/transformers/gemma-3-4b-it/1`, targeted for offline Kaggle CPU
with `torch_dtype="auto"`. GPU quota was unavailable, so we tested the smaller
1B route first. Its completed three-case Kaggle run produced zero pipeline
passes: two extraction generations returned, one generation failed, and none
passed extraction validation. A local 4B HS-001 probe then completed the full
canonical pipeline in 59.532 seconds with gross sales of INR 4,050, operating
balance of INR 3,750, five guarded cards, and receipt ID
`hs_071152477f8761d6b9d1`. It still omitted the expected rice reorder fact. A
captured local HS-003 extraction also passed normalization and produced the
correct INR 3,100 cash, INR 2,250 UPI, INR 450 credit, and INR 5,800 gross-sales
ledger, while its stock labels remained imperfect. These are local route-choice
observations—not Kaggle 4B results or multilingual-quality proof. Short inputs,
strict JSON, source spans, deterministic arithmetic, visible failure, and no
proprietary API continue to bound the model.

## Evaluation plan and current evidence

We froze twelve synthetic, non-PII notes before seeing model results. They cover
ordinary English and Bangla, Banglish and Hinglish code switching, customer
credit, a cash stock purchase, a missing UPI amount, ambiguous debt direction,
a deterministic component sum, a conflicting stated total, a refund outflow,
received/sold/remaining stock observations, an unsupported old-credit
collection, and two prompt injections.

We will report strict JSON rate, schema validity, source-span validity,
transaction/inventory/credit extraction F1, ambiguity and injection recall,
exact deterministic metrics, unsupported amounts in prose, and a small human
review of language clarity. Model extraction errors and verifier arithmetic bugs
are counted separately.

The current schema has no dedicated stated-total, refund subtype,
old-credit-collection, completeness, or stock-reconciliation field. Those cases
are retained to expose the boundary: conflicts and unsupported collections stay
ambiguous, the refund is an expense outflow, and stock values remain separate
observations. The requested output language is an action-stage prompt
constraint, but the deterministic parser does not classify language adherence,
so localized prose is evaluated rather than assumed.

**Draft evidence boundary:** the attached Kaggle 4B run is pending. The failed
Kaggle 1B baseline and local 4B probes explain model selection, but they do not
authorize a 4B Kaggle pass rate, accuracy, multilingual-quality, robustness,
latency, memory, or end-to-end success claim. Before submission, this paragraph
must be replaced only with results from a completed 4B Kaggle kernel and linked
receipt; failures must remain visible.

## Why it matters

HisabSaathi does not ask a shop owner to become a data-entry clerk. It meets the
owner at the note they already write, while preserving a crucial trust boundary:
the model interprets language, but it does not get the final word on arithmetic.
That separation also makes the output inspectable. A highlighted phrase can be
traced to a fact, a fact to a checked metric, and an unresolved phrase to one
focused question.

The design favors local weights because a real shop note may contain sensitive
commercial or customer context, connectivity may be unreliable, and per-token
fees are a poor fit for a daily low-margin workflow.

## Limitations and next steps

This prototype uses twelve builder-authored synthetic cases, not field data. A
4B model may omit facts, mishandle romanization, or produce awkward Bengali or
Hindi. Source-span and arithmetic checks cannot detect every semantic mistake:
Gemma could omit a phrase or assign an instruction-sourced number the wrong
transaction role while still producing grounded JSON.
The sanitized second-stage projection still contains some model-authored text
fields, and the nonnumeric prose gate cannot detect every misleading sentence.
Output-language adherence is prompted but not deterministically validated. The
language label itself is restricted to `English`, `বাংলা`, or `हिन्दी`, so
arbitrary instruction-like labels are rejected before the action prompt. We do
not store real ledgers or PII and have not validated the product with shop
owners.

Next steps are participatory testing with consenting kirana owners, local PII
redaction, user-configured stock thresholds, speech input, correction feedback,
and a broader receipted 4B evaluation. Any move toward persistent accounting,
credit decisions, or automated ordering requires new safety, privacy, and
domain review.

## Links

- [Competition](https://www.kaggle.com/competitions/gemma-for-bharat-gd-go-c-jis-university-2026)
- [Gemma 3 model card](https://ai.google.dev/gemma/docs/core/model_card_3)
- Public notebook, repository, video, cover, and execution receipt: **pending publication**
