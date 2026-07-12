# Evaluation protocol

## Status

The frozen input is [`../evaluation/fixtures.json`](../evaluation/fixtures.json),
created during the official build window with twelve synthetic notes and no real
personal data. The deadline Kaggle 4B notebook runs exactly HS-001 and HS-003;
the remaining ten cases stay specified for a broader follow-up. No Kaggle 4B
score is measured in this document.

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

The evaluation harness should additionally score required warnings, fixture
forbidden claims, injection echoes, and requested-language script. Those are
planned evaluation checks, not controls currently enforced by the core action
parser. The requested-language label is propagated to the action prompt, but
the parser does not itself classify the returned language.

### Human review rubric

One reviewer assigns 0–2 on each dimension, with examples retained:

- number fidelity;
- uncertainty clarity;
- language comprehensibility;
- action usefulness; and
- boundary clarity.

Human review is qualitative prototype evidence, not field validation.

## Planned report

The run should emit:

- per-case JSONL with model output, validation errors, verified metrics, and
  gate results;
- runner-returned JSON plus normalized JSON hashes, without treating either as
  fixture-derived correction;
- aggregate JSON with numerators and denominators, never percentages alone;
- redacted Markdown summary;
- exact fixture/model/prompt/schema/source hashes; and
- kernel URL/version, wall time, CPU/RAM information, and dependency versions.

## Claim gate

Until the 4B report exists and is downloaded from a completed Kaggle kernel, say
only that twelve cases are specified, two are selected for the bounded Kaggle
run, the Kaggle 1B baseline failed all three attempted pipelines, and local 4B
probes informed routing. Do not turn local observations into Kaggle 4B pass,
language-quality, robustness, or support claims.
