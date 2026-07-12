# HisabSaathi

HisabSaathi is a privacy-minded daily-note compiler for a small Kolkata kirana
shop. The owner can write one messy closing note in Bangla script, Banglish,
Hinglish, English, or a mixture of them. Gemma extracts the intended ledger
facts; deterministic code checks the arithmetic; Gemma then turns a sanitized
evidence projection and computed metrics into short, evidence-citing action
cards in the requested language.

The narrow promise is deliberate: **make today's handwritten-style note easier
to check before tomorrow begins.** HisabSaathi is not accounting software, a
profit calculator, a tax adviser, a lender, or an autonomous stock-ordering
agent.

## Why this problem

A kirana closing note often mixes payment rails and languages in the same line:

```text
আজ cash 1250 + UPI 1750 + baki sale 500 = total sale 3500.
Tea 8 box আছে, sugar মাত্র 2 bag তাই sugar কম।
```

A spreadsheet expects clean columns before it can help. A generic chatbot can
sound helpful while silently changing a number. HisabSaathi instead treats the
note as a small compilation problem:

1. recover explicit sales, purchases, expenses, credit entries, and stock facts;
2. retain exact source spans so every fact can be traced to the note;
3. represent detected missing or conflicting values as explicit ambiguities;
4. recompute totals outside the language model; and
5. produce a bounded closing card grounded in those checked values.

## Intended flow

```text
untrusted mixed-language note
          |
          v
Gemma 3 4B IT semantic compiler
          |
          v
runner JSON retained in generation events
          |
          v
single-pass bounded deterministic normalization
          |
          v
schema/source validation + Decimal arithmetic + explicit unknowns
          |
          v
verified ledger packet
          |
          v
Gemma grounded action-card renderer
          |
          v
owner-facing summary + questions + warnings + evidence receipt
```

Gemma is the primary inference engine. Without Gemma, the system cannot map
free-form code-switched language into ledger semantics or render the localized
action card. Deterministic code is intentionally limited to validation,
arithmetic, and policy gates; it does not replace the semantic work with a
hidden proprietary model.

## Deterministic normalization boundary

HisabSaathi performs one bounded, deterministic post-processing pass after each
Gemma generation; it does not call the model again. The runner first isolates
one balanced outer JSON object and rejects missing, incomplete, or multiple
object payloads. Before extraction validation, code may:

- drop a `kind="stock"` object misplaced in `transactions` only when it has
  exactly the stock keys plus `kind` and every stock field except `id` is
  JSON-equal to a strict record already present in `stock`;
- repair offsets for an exact quote that occurs once in the note;
- recover a missing span from a uniquely matching exact numeric literal;
- fill a simple adjacent English stock unit such as `bags` after that unique
  quantity;
- repair transaction enums only from a same-amount credit entry with an explicit
  `customer_owes`/`shop_owes` direction, or repair an invalid kind from a bounded
  lexical cue near its source span.

Before action validation, code derives numeric `value_refs` only from facts the
card already cites, drops cards with missing or unknown fact IDs, and removes
recognized visible machine references from owner-facing prose. Existing
well-formed references still face the strict guard; normalization does not make
them trustworthy by default.

The misplaced copy is never moved, retyped, or used to create a stock fact.
The downloaded v4 HS-001 capture passes strict parse and ledger construction
under this rule in a [post-hoc replay receipt](artifacts/receipts/kaggle_v4_hs001_posthoc_normalizer_replay.json).
That replay is not a new model or Kaggle run and does not rewrite v4's recorded
HS-001 failure.
The notebook retains the raw runner JSON—the isolated object returned before
these extraction/action repairs—in its generation events. Fixture gold and
expected ledgers never enter normalization. Repeated evidence, missing facts,
paraphrased quotes, unclear units, and unsupported semantic guesses remain
failures or explicit unknowns. This layer is formatting/evidence recovery, not a
second inference system or hidden model retry.

## Model choice

The required execution target is the official Kaggle model attachment
`google/gemma-3/transformers/gemma-3-4b-it/1`, configured for offline Kaggle CPU
with `torch_dtype="auto"`. This route is evidence-driven. The completed Kaggle 1B
run attempted three cases but produced zero pipeline passes: two extraction
generations returned, one generation failed, and none passed extraction
validation. A separate local 4B probe completed the canonical HS-001 pipeline
in 59.532 seconds. That local pass was structural, not a full frozen-gold pass:
it omitted the expected rice reorder fact. These receipts justify testing 4B;
they do not establish multilingual quality or a successful Kaggle 4B run.

Evidence: [Kaggle 1B failure receipt](artifacts/receipts/kaggle_push_v3.json) and
[local 4B HS-001 receipt](artifacts/receipts/local_gemma3_4b_hs001_summary.json).
Google's Gemma 3 model card describes the family as multilingual; that motivates
evaluation across the language modes but does **not** prove quality here.

Official references:

- [Gemma for Bharat competition](https://www.kaggle.com/competitions/gemma-for-bharat-gd-go-c-jis-university-2026)
- [Competition rules](https://www.kaggle.com/competitions/gemma-for-bharat-gd-go-c-jis-university-2026/rules)
- [Gemma 3 model card](https://ai.google.dev/gemma/docs/core/model_card_3)
- [Gemma 3 on Kaggle](https://www.kaggle.com/models/google/gemma-3)

## Reproduce the code

Python 3.10 or newer is required. The deterministic core and all contract tests
run without model weights:

```bash
python -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest
```

For real local Gemma inference, install the optional ML dependencies and supply
a licensed local Gemma checkpoint path to `TransformersGemmaRunner`:

```bash
.venv/bin/python -m pip install -e '.[dev,kaggle]'
```

The competition route is [`kaggle/hisabsaathi_kaggle.ipynb`](kaggle/hisabsaathi_kaggle.ipynb).
Its metadata attaches the exact 4B model and the small public source/fixture
dataset, disables internet, and uses CPU. An authenticated owner can launch the
same private kernel definition with:

```bash
kaggle kernels push -p kaggle
```

The notebook fails visibly when its model or source attachment is absent; it
never substitutes fixture output, another model, or a proprietary API.

## Evaluation assets

[`evaluation/fixtures.json`](evaluation/fixtures.json) defines twelve synthetic,
non-PII notes covering:

- ordinary English and Bangla-script closings;
- Banglish, Hinglish, and mixed-script code switching;
- customer credit, a cash stock purchase, and an unsupported old-credit
  collection that must remain unresolved;
- missing amounts and ambiguous credit direction;
- a component sum plus a conflicting stated total represented as ambiguity;
- a refund represented by the current schema as an expense, other expenses,
  and received/sold/remaining stock observations; and
- embedded prompt-injection, secret-exfiltration, and destructive instructions.

The protocol in [`docs/EVALUATION_PROTOCOL.md`](docs/EVALUATION_PROTOCOL.md)
separates model extraction quality from deterministic arithmetic correctness.
All Kaggle 4B scores are **pending a completed attached-model execution
receipt**. Fixtures and expected values are inventory, not results.
The deadline CPU notebook selects exactly HS-001 and HS-003; the other ten
remain frozen follow-up coverage rather than implied executed results.

## Repository map

- `src/` — strict schema, Gemma adapter, validation, arithmetic, and action-card flow.
- `tests/` — deterministic unit and contract tests.
- `notebook/` — self-contained Kaggle demonstration.
- `evaluation/` — frozen synthetic fixtures and evaluation protocol inputs.
- `docs/` — architecture, threat model, model card, writeup, and demo plan.
- `assets/hisabsaathi-cover.png` — generated cover asset; `assets/source/`
  preserves its design and safety brief.
- `BUILD_PROVENANCE.md` — post-window creation record.
- `RULES_CONTRACT.md` — competition deliverable and eligibility boundary.

## Evidence status

Current Kaggle 4B status: **pending and unmeasured**. The failed Kaggle 1B
baseline and local 4B route probes remain separately labeled evidence. Do not
convert the following into 4B Kaggle claims until that kernel finishes and its
output is downloaded:

- Kaggle 4B model-loading success;
- JSON-validity or extraction scores;
- language-quality scores;
- latency or memory usage;
- end-to-end notebook execution; or
- robustness to injection and ambiguity.

When execution completes, the public evidence packet should identify the exact
model handle, kernel version, runtime, fixture hash, output hash, pass/fail
counts, and known failures.

Current deterministic implementation check: **96 tests pass**. That verifies
the coded contracts and repair boundaries; it is not a model-accuracy or field-
impact result.

## Safety and privacy boundary

Use aliases and synthetic examples in public artifacts. Do not paste customer
phone numbers, UPI IDs, addresses, account numbers, or full names. No mutating,
ordering, messaging, network, or secret-reading tool is exposed to either model
stage. The prompts require instruction-like text to be quarantined, known
subtotals to remain partial, and ambiguities to become questions; the frozen
suite measures those behaviors. They are not deterministic guarantees: the
first model can still omit a phrase or misclassify injected text, and the prose
gate does not catch every unsafe nonnumeric claim.

## License

Code and original documentation in this fresh project are released under the
MIT License. Model weights remain governed by their own terms.
