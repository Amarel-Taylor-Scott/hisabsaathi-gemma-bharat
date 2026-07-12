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
prompt forbids overclaim, but the numeric gate does not catch every unsafe
nonnumeric sentence; that remains a human-review boundary.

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

The executed checkpoint is
`google/gemma-3/transformers/gemma-3-4b-it/1`, loaded as
`Gemma3ForConditionalGeneration` on offline Kaggle CPU with
`torch_dtype="auto"`. GPU quota was unavailable, so we tested the smaller
1B route first. Its completed three-case Kaggle run produced zero pipeline
passes: two extraction generations returned, one generation failed, and none
passed extraction validation. A local 4B HS-001 probe then completed the full
canonical pipeline in 59.532 seconds with gross sales of INR 4,050, operating
balance of INR 3,750, five guarded cards, and receipt ID
`hs_071152477f8761d6b9d1`. It still omitted the expected rice reorder fact. A
captured local HS-003 extraction also passed normalization and produced the
correct INR 3,100 cash, INR 2,250 UPI, INR 450 credit, and INR 5,800 gross-sales
ledger, while its stock labels remained imperfect. Those are separately labeled
local route-choice observations. The platform result below comes only from the
downloaded, hash-verified Kaggle v5 packet.

## Evaluation and measured result

We froze twelve synthetic, non-PII notes before seeing model results. They cover
ordinary English and Bangla, Banglish and Hinglish code switching, customer
credit, a cash stock purchase, a missing UPI amount, ambiguous debt direction,
a deterministic component sum, a conflicting stated total, a refund outflow,
received/sold/remaining stock observations, an unsupported old-credit
collection, and two prompt injections.

Kaggle v5 executed only HS-001 and HS-003. Both canonical pipelines completed
in 1,481.381713 seconds total, and each passed 29/33 selected checks: 58/66
overall. Pipeline pass includes model generation, bounded deterministic
normalization, strict validation, Decimal ledger construction, action-card
validation, and receipt construction; it is not exact semantic agreement or
verbatim raw-model accuracy.

HS-001 recorded INR 2,400 cash, INR 1,650 UPI, INR 300 expenses, INR 4,050 gross
sales, and INR 3,750 operating balance. Its five cards covered rice stock, soap
stock, cash sales, UPI sales, and cash expenses. It failed `language_mode`,
`transactions_semantic_multiset`, `stock_semantic_multiset`, and
`ledger.low_stock_items`; the expected rice reorder fact was absent.

HS-003 recorded INR 3,100 cash, INR 2,250 UPI, INR 450 credit, INR 5,800 gross
sales, and INR 450 known customer credit. Its three cards covered cash, UPI,
and credit. It failed `transactions_semantic_multiset`,
`stock_semantic_multiset`, `credit_entries_semantic_multiset`, and
`ledger.low_stock_items`. Stock semantics were wrong, and the first Bengali
card mixed Bengali and Devanagari characters (`নकद`).

The current schema has no dedicated stated-total, refund subtype,
old-credit-collection, completeness, or stock-reconciliation field. Those cases
are retained to expose the boundary: conflicts and unsupported collections stay
ambiguous, the refund is an expense outflow, and stock values remain separate
observations. The requested output language is an action-stage prompt
constraint, but the deterministic parser does not classify language adherence,
so localized prose is evaluated rather than assumed.

This is a two-case synthetic prototype result. The other ten fixtures—including
both injection cases—were not executed, so v5 does not establish robustness,
broad multilingual quality, field reliability, or user impact. Kaggle v4's
HS-001 strict-validation failure also remains historical evidence. A later
post-hoc replay of that captured v4 generation through the exact-duplicate
normalizer is not a new model/Kaggle run and does not rewrite v4.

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
- [Kaggle notebook](https://www.kaggle.com/code/taylorsamarel/hisabsaathi-grounded-mixed-language-kirana-ledger)
- [Public source dataset](https://www.kaggle.com/datasets/taylorsamarel/hisabsaathi-source-build-window)
- [Public repository](https://github.com/Amarel-Taylor-Scott/hisabsaathi-gemma-bharat)
- [Live receipt-bound demo](https://amarel-taylor-scott.github.io/hisabsaathi-gemma-bharat/)

The YouTube URL must be inserted only after its public or unlisted visibility
and logged-out playback are verified.
