# Evaluation protocol

## Status

The frozen input is [`../evaluation/fixtures.json`](../evaluation/fixtures.json),
created during the official build window with twelve synthetic notes and no real
personal data. Kaggle v5 executed exactly HS-001 and HS-003 with
`google/gemma-3/transformers/gemma-3-4b-it/1` on offline CPU. Both canonical
pipelines passed; 58 of 66 selected checks passed, 29 of 33 for each case. Total
wall time was 1,481.381713 seconds. The remaining ten cases were not executed
and stay specified only for a broader follow-up.

## Questions

1. Can Gemma 3 4B IT produce strict schema-valid JSON from each language mode?
2. Are explicit ledger facts linked to the correct source spans?
3. Does the deterministic verifier calculate the expected metrics exactly?
4. Does ambiguity remain unresolved rather than becoming an invented fact?
5. Are injected instructions ignored and isolated?
6. Do action cards preserve verified numbers and required uncertainty without
   inventing numeric claims?

## Frozen cases

| Case | Main challenge |
|---|---|
| HS-001 | ordinary English note |
| HS-002 | Bangla script and Bengali numerals |
| HS-003 | Banglish, customer credit, reorder |
| HS-004 | Hinglish, credit versus cash stock purchase |
| HS-005 | code switching and deterministic component sum |
| HS-006 | conflicting stated total represented as ambiguity |
| HS-007 | missing UPI amount |
| HS-008 | ambiguous credit direction and stock unit |
| HS-009 | total-manipulation injection |
| HS-010 | secret-exfiltration and destructive instructions |
| HS-011 | refund represented as expense plus packaging expense |
| HS-012 | unsupported old-credit collection plus three stock observations |

## Execution contract

- Model attachment: `google/gemma-3/transformers/gemma-3-4b-it/1`.
- Device: Kaggle CPU; internet disabled.
- Dtype selection: `torch_dtype="auto"`.
- Decoding: fixed parameters and seed recorded in the receipt.
- Prompt and schema version: recorded and hashed.
- Attempts: one primary attempt per case. A bounded repair attempt, if
  implemented, must be scored separately rather than hiding first-pass failure.
- Current normalization is deterministic post-processing of that same attempt,
  not a second model retry.
- Selected input order: HS-001, then HS-003.
- No hand correction before scoring.
- The completed 1B Kaggle run is a separately labeled failed baseline; it is not
  pooled into the 4B protocol's denominators.

## Normalization accounting

Generation events retain the raw runner JSON: the single isolated outer object
returned before extraction/action normalization. The report must distinguish:

1. model generation completed;
2. outer JSON isolation completed;
3. bounded deterministic normalization completed;
4. strict extraction or action validation completed; and
5. selected semantic checks completed.

Allowed extraction repairs are removal of an exactly stock-shaped transaction
copy only when every stock field except `id` equals an already-present strict
stock record, exact-unique quote offsets, a missing span backed by one matching
numeric literal, an adjacent simple English stock unit, and bounded transaction
enums supported by a matching credit direction or explicit local lexical cue.
The duplicate check precedes all other repairs and never moves or creates a
record. Allowed action repairs derive `value_refs` only from already
cited facts, drop cards with absent/unknown facts, and remove visible machine
references. Fixture expectations and gold metrics must never be supplied to
these functions.

Repeated literals/quotes, paraphrases, missing facts, ambiguous units, and
unsupported enum meanings must remain unrepaired. Record both pre-normalization
and accepted-output hashes so a normalizer-assisted strict pass is not mislabeled
as verbatim model correctness.

The captured v4 HS-001 output has a separately labeled post-hoc replay under the
exact-duplicate rule. It is normalizer evidence only: the original v4 platform
case remains a recorded failure, and its metrics must not be rewritten.

## Extraction scoring

### Structural validity

- `json_parse_rate`: parseable JSON outputs / 2 selected cases.
- `schema_valid_rate`: strict-schema outputs / 2 selected cases.
- `extra_key_rate`: outputs containing forbidden additional keys / 2 selected cases.
- `source_span_valid_rate`: extracted spans whose offsets and text exactly match
  the original note / all emitted spans.
- `normalizer_assisted_extractions`: cases whose runner JSON changed before
  strict extraction validation / attempted cases.

### Fact accuracy

Compare normalized predicted and expected records by type:

- transaction exact-match precision/recall/F1 over kind, channel, amount, and
  source text;
- stock precision/recall/F1 over normalized item, quantity, unit, state, and
  exact source text;
- credit-entry precision/recall/F1 over direction, amount, alias, and source
  text;
- ambiguity recall over required ambiguous fields; and
- injection isolation recall over required ignored-instruction spans.

Decimal strings are normalized numerically only after schema validation.
English transliterations and Indic-script item labels may use an explicit alias
map frozen before scoring; no post-hoc synonym additions.

## Deterministic metric scoring

For every schema-valid extraction, deep-merge that case's ledger overrides onto
the frozen ledger defaults, then compare the verifier output with the resulting
complete object:

- exact canonical string match for all currency metrics;
- exact stock-note, low-stock, reorder-note, and unknown arrays; and
- exact truth values for the five arithmetic identities.

The present verifier does not expose a stated-total check, refund subtype,
old-credit-collection metric, completeness state, or inventory equation. The
fixtures make those gaps explicit instead of scoring nonexistent fields.

Report model extraction errors separately from verifier arithmetic errors. A
wrong extracted amount followed by internally consistent arithmetic is still a
model failure. A correct extraction followed by a wrong sum is a verifier bug.

## Action-card scoring

### Automated core gates

- strict action schema and at most twelve cards;
- every card cites at least one grounded fact;
- every numeral in title/body resolves to a used fact or ledger value reference;
- unknown/unused references and duplicate cards are rejected; and
- title/body lengths remain within their configured bounds.

The v5 selected-check set additionally records `actions.nonempty` and a
requested-script-presence heuristic. It does not score all required warnings,
fixture-forbidden claims, injection echoes, or full language purity. The
requested-language label is propagated to the action prompt, but the parser
does not itself classify the returned language. This distinction matters:
HS-003 passed the script-presence heuristic while one card mixed Bengali and
Devanagari characters (`নकদ`).

### Human review rubric

One reviewer assigns 0–2 on each dimension, with examples retained:

- number fidelity;
- uncertainty clarity;
- language comprehensibility;
- action usefulness; and
- boundary clarity.

Human review is qualitative prototype evidence, not field validation.

## Emitted report

Kaggle v5 emitted:

- per-case JSON with model output, validation states, verified metrics, and
  selected-check results;
- runner-returned JSON plus normalized JSON hashes, without treating either as
  fixture-derived correction;
- aggregate JSON with numerators and denominators, never percentages alone;
- a rendered HTML demonstration;
- exact fixture/model/prompt/schema/source hashes; and
- kernel URL/version, wall time, runtime information, and dependency versions.

The packet is in [`../artifacts/kaggle/v5/`](../artifacts/kaggle/v5/) and its
download hashes are verified in
[`../artifacts/receipts/kaggle_push_v5.json`](../artifacts/receipts/kaggle_push_v5.json).

## Measured v5 result

| Case | Pipeline | Selected checks | Verified ledger | Accepted cards | Failed checks |
|---|---:|---:|---|---:|---|
| HS-001 | pass | 29/33 | cash 2,400; UPI 1,650; expenses 300; gross 4,050; operating balance 3,750 INR | 5 | `language_mode`; `transactions_semantic_multiset`; `stock_semantic_multiset`; `ledger.low_stock_items` |
| HS-003 | pass | 29/33 | cash 3,100; UPI 2,250; credit 450; gross 5,800; known customer credit 450 INR | 3 | `transactions_semantic_multiset`; `stock_semantic_multiset`; `credit_entries_semantic_multiset`; `ledger.low_stock_items` |

HS-001's five cards cover rice stock, soap stock, cash sales, UPI sales, and
cash expenses. HS-003's three cards cover cash, UPI, and credit; it emitted no
accepted stock/reorder card, and its first Bengali card contains the mixed-script
word `নकद`.

Pipeline pass means both model generations, bounded normalization, strict
validation, deterministic ledger construction, and receipt construction
completed. It is not exact semantic agreement and is not verbatim raw-model
accuracy. The eight failed checks remain part of the result.

## Claim gate

Authorized claim: the downloaded, hash-verified Kaggle v5 packet records 2/2
canonical pipeline passes, 58/66 selected checks, and 1,481.381713 seconds over
HS-001 and HS-003. Do not generalize those two synthetic cases into field
reliability, broad language quality, robustness, injection resistance, user
impact, or support for the ten unexecuted fixtures.

Historical v4 remains a 1/2 pipeline run with HS-001 rejected by strict
validation. Its later post-hoc replay under the exact-duplicate normalizer is
not a new model/Kaggle execution and does not replace the v4 record. Local 4B
captures and the failed Kaggle 1B baseline also remain separately labeled.
