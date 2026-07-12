# Demo script and storyboard

Maximum runtime: 2:45. Use only the downloaded, hash-verified Kaggle v5 packet.
The run used two synthetic notes; do not imply field testing or robustness.

Build the receipt-bound media packet with:

```bash
.venv/bin/python -m pip install -e '.[media]'
.venv/bin/python tools/build_demo_media.py \
  --kaggle-output artifacts/kaggle/v5 \
  --out-dir artifacts/media
```

The builder verifies the notebook artifacts against the run receipt, embeds the
downloaded HTML, and refuses a video longer than 165 seconds.

## 0:00–0:18 — One user, one problem

Visual: cover, then the synthetic HS-003 closing note.

Narration:

> A small Kolkata kirana owner may close the day in Banglish, English payment
> terms, cash, UPI, and credit—all in one line. HisabSaathi turns that note into
> checked next steps without sending it to a proprietary API.

## 0:18–0:48 — Gemma performs the semantic work

Visual: show the exact Kaggle model handle and the HS-003 note beside its parsed
cash, UPI, credit, and stock records.

Narration:

> The core inference engine is `google/gemma-3/transformers/gemma-3-4b-it/1`,
> loaded offline on Kaggle CPU. Gemma maps code-switched language into
> source-linked records. A bounded deterministic pass repairs only disclosed
> representation defects; it cannot invent missing semantics.

On screen: kernel v5; 12 frozen synthetic fixtures; selected HS-001 and HS-003;
total wall time 1,481.381713 seconds.

## 0:48–1:12 — Model interprets; code verifies

Visual: switch from the model JSON to the HS-003 verifier panel.

Narration:

> Exact Decimal code—not the model—computed INR 3,100 cash, INR 2,250 UPI,
> INR 450 credit, INR 5,800 gross sales, and INR 450 known customer credit.
> Three accepted cards cite the cash, UPI, and credit facts.

## 1:12–1:40 — Passes and misses stay separate

Visual: show the HS-001 ledger and selected-check panel, then the failed-check
names for both cases.

Narration:

> Both selected pipelines completed, but pipeline success is not semantic
> perfection. Each passed 29 of 33 selected checks—58 of 66 overall. HS-001
> computed INR 4,050 gross sales and INR 3,750 operating balance with five
> cards, but missed the expected rice reorder signal. HS-003 got its financial
> ledger while misreading stock and credit source text.

On screen:

- HS-001 failures: `language_mode`, `transactions_semantic_multiset`,
  `stock_semantic_multiset`, `ledger.low_stock_items`.
- HS-003 failures: `transactions_semantic_multiset`,
  `stock_semantic_multiset`, `credit_entries_semantic_multiset`,
  `ledger.low_stock_items`.

## 1:40–2:03 — Show the language limitation

Visual: zoom into the first HS-003 card and highlight `নकद`; show the structured
ledger beside it.

Narration:

> The first Bengali card mixes Bengali and Devanagari characters. Our simple
> script-presence check passed, so this visible error is a reminder that a
> heuristic is not language-quality proof.

## 2:03–2:27 — Evidence boundary

Visual: architecture strip plus the ten unexecuted frozen cases, including
HS-009 and HS-010.

Narration:

> This is one hash-verified Kaggle run over two builder-authored synthetic notes.
> The other ten fixtures, including injection cases, were not executed. We make
> no field, robustness, broad multilingual-quality, or user-impact claim.

## 2:27–2:45 — Close

Visual: accepted action cards beside the evidence receipt.

Narration:

> HisabSaathi meets a shop owner at the note they already write. Gemma handles
> language; deterministic code checks numbers; failures stay visible. The next
> step is testing with consenting kirana owners—not automating their decisions.

## Historical evidence boundary

Do not present v4 as a pass. Kaggle v4 recorded HS-001 as a strict-validation
failure. Its later post-hoc exact-duplicate-normalizer replay used the captured
generation; it was not a new model/Kaggle run and does not rewrite v4.
