# Week 06 retrieval fixtures

Everything in this folder is synthetic and was written for this lab (Apache-2.0, the
repository license). The corpus is the Week 05 policy set in
[`../synthetic/policies`](../synthetic/policies); no text is copied from any real policy.

## `fixed_vectors.json`

The fixed embedding space used by default. It is a fixture, not a model: at run time the
embedder only looks vectors up and never computes one from text.

- **Spec**: model ID `fixed-policy-vectors`, revision `v1`, dimension 11, metric `cosine`,
  normalization `none` (vectors are stored as authored; cosine does not depend on length),
  document encoder `fixture-document-lookup-v1`, query encoder `fixture-query-lookup-v1`,
  query normalization `nfc-strip-casefold-collapse-whitespace-v1`. Its identity, stored with
  every vector, is `fixed-policy-vectors@v1#91af5043c1ab0691` (the first 16 hex digits of
  the SHA-256 of the whole spec).
- **Axes**: ten named topics (card disputes, fees and overdrafts, account lifecycle, limits
  and approvals, branch cash, fraud, records and instructions, staff roles, refunds and
  suppliers, lab disclaimer) and one reserved axis (index 10).
- **Document vectors** (52): one per distinct structural-400 chunk text of the committed
  manifest and of the `tenant-a/policy-01` v2 variant, keyed by the SHA-256 of the exact
  chunk text. `example_source` names one locator with that text, as a reading aid only.
  The same text in another tenant gets the same vector.
- **Query vectors** (12): keyed by the normalized query text only. No case ID, principal or
  expected source appears, so a label can never select a vector.
- **Reserved vector**: a query that is not listed gets `(0, ..., 0, 1)`. Every document
  vector has 0 on that axis, so its cosine with any document is 0 and it never passes the
  0.25 threshold. This is fixture behavior only, not open-domain semantics.

### How the numbers were made

`labs/week06/build_fixed_vectors.py` holds a short hand-written lexicon per axis (general
banking words and a few synonyms). Coordinate `i` of a text is the number of distinct
lexicon terms of axis `i` that the text contains, using the Week 05 `query_terms`
tokenizer (lower-case ASCII words, stop words removed). Generic words such as account, card,
bank, policy and customer belong to no axis.

The lexicon was written by the same author as the 15 queries. It is therefore **not**
independent evidence, and the resulting similarities show how ranking, thresholds and
filters behave, not how a learned model would rank. Several limits follow directly from the
method and are visible in the comparison: many chunks share a direction and tie at cosine
1.0, a query whose words are in no axis (for example "two years" for dormancy) gets the
reserved vector, and an axis word in an unrelated chunk (for example "closing" in a cash
count) adds false similarity.

### Regenerating

The committed file must equal the builder output; a test checks this.

```bash
uv run --locked python -m labs.week06.build_fixed_vectors --check   # verify
uv run --locked python -m labs.week06.build_fixed_vectors           # rewrite
```

Re-embedding is required, and the revision must change (for example to `v2`), whenever a
lexicon term, an axis, the tokenizer, the chunker or the query normalization changes. A
store built with `v1` refuses `v2` vectors even though the dimension is the same.

## `retrieval_dev.jsonl`

Exactly 15 labeled cases, one JSON object per line. Fields:

| Field | Meaning |
| ----- | ------- |
| `case_id` | `w06-c01` to `w06-c15` |
| `query` | the query text |
| `server_fixture_id` | the server-owned simulated principal the offline runner uses (`teller-a`, `payments-a`, `teller-b`); never sent to the API |
| `expected_accessible_source_ids` | version-bound source URIs that answer the query and that this principal may read |
| `expect_no_evidence` | true exactly when no accessible source answers it |
| `category` | the scenario type |
| `rationale` | why the label is what it is |

Labels were written from the policy text and metadata before any run, not from retrieved
results. Three queries are reused from the Week 05 demo (`card dispute window calendar
days`, `wire transfer daily limit dual approval`, `approve pending refund review`); twelve
cases were added to reach 15. No earlier retrieval dataset existed in the repository.

Coverage: literal overlap (c01, c05, c13), the same query under two scopes (c01/c02 and
c03/c04), restricted data denied and granted (c03, c04, c12), a source only in the other
tenant (c11), paraphrases (c06, c07, c08, c15), an ambiguous query with two acceptable
sources (c09), two related sources (c14) and an out-of-domain question (c10). Four cases
expect no evidence; in three of them (c03, c11, c12) a forbidden source would otherwise
match.

Limits: 15 cases on 10 short synthetic documents are a teaching set. The labels reflect one
author's reading; there is no second annotator and no holdout split.

# Week 07 fixtures

The Week 07 fixtures are synthetic too, written for this lab (Apache-2.0). They use the same
Week 05 corpus and the same Week 06 fixed vectors; no new vector was added, so a Week 07
query that the vector fixture does not list gets the reserved vector and an empty dense
branch. All four files are validated as a whole when loaded; nothing partial is used.

## `hybrid_dev.jsonl`

Exactly 20 labeled cases for the vector-only, BM25-only, hybrid and simulated-rerank
comparison. Fields are those of `retrieval_dev.jsonl` plus:

| Field | Meaning |
| ----- | ------- |
| `case_id` | `w07-c01` to `w07-c20` |
| `reused_from` | the Week 06 case it repeats (`w06-c01` to `w06-c15`), or null for a new case |
| `expected_outcome` | `answer` or `abstain`: what a grounded answer step should do |

Cases `w07-c01` to `w07-c15` reuse the 15 Week 06 cases with the same query, principal and
expected sources (a test checks this). `w07-c09` keeps its two acceptable sources but is
relabeled `ambiguous_conflicting` with expected outcome `abstain`: the two exceptions
sections state different rules and the question does not say which policy it means. Five
cases are new: an exact amount the restricted wire policy contains (`w07-c16`, payments-a)
and the same text under teller-a (`w07-c17`, expected empty), the named scheme `Café
Rewards` (`w07-c18`), an unanswerable loan question (`w07-c19`) and a dispute window
question whose evidence states 60 and 120 calendar days for different conditions
(`w07-c20`, expected abstention).

Labels were written from the policy text and access metadata before any Week 07 run. One
author wrote them; there is no second annotator and no holdout split. Twelve cases expect an
answer and eight expect abstention; fourteen have expected sources and six expect no
accessible evidence.

## `reranker_scores.json`

Hand-written **simulated** pair scores for the fixture reranker, keyed by the normalized
query and the SHA-256 content hash of a chunk text (so identical text gets the same score in
every tenant). `example_source` names one locator with that text, as a reading aid only.
Pairs that are not listed get `default_score` 0.0, so their fused order is kept. The 39
scores were written by reading each candidate chunk against its query; the same author wrote
the case labels, so the scores are not independent evidence. They are control-flow inputs
for tests and the demo, not model predictions and not a benchmark.

## `query_variants.json`

Three entries of deterministic query variants: a named scheme plus a month (`rw-01`), an
exact amount (`rw-02`) and a two-part request decomposed into subqueries (`rw-03`). Each
variant records `expect_accepted`, and a test checks that the constraint check reaches
exactly that decision. Variants are fixture text, not language-model rewrites.

## `answer_responses.json`

Scripted replies for the Week 04 `MockProvider`, in the Week 04 scenario format. `routes`
maps a server-side principal and a normalized query to a scenario; every other pair gets
`default_scenario`, which abstains. Eleven scenarios answer with exact quotes copied from the
cited chunks (a test checks every quote against the canonical chunk text), two abstain on
purpose (conflicting or insufficient evidence) and one is the default abstention. Usage
counts are null: the mock reports no token counts. A scripted reply does not read the
prompt, so the same reply is validated against whatever evidence each configuration
retrieved; when its cited chunk was not retrieved, the answer is rejected.

## Reproducing

The four Week 07 files were written once with a short throwaway helper that read chunk IDs,
content hashes and texts from the committed corpus and checked every quote; the helper is
not committed. To check them, run the Week 07 tests (`uv run --locked pytest -q
tests/week07`): they validate every file, every content hash, every quote and every
expected rewrite decision, and the demo prints the SHA-256 of each file.

# Week 08 fixtures

The Week 08 evaluation fixtures are synthetic too, written for this lab (Apache-2.0). They
add no document and no vector, and they change no earlier fixture. Every file is validated as
a whole when loaded (strict JSON, duplicate keys rejected, unknown fields rejected); nothing
partial is used.

## The evaluation corpus (`eval-corpus-v1`)

The committed Week 05 `manifest.json`, plus one trusted Week 05 update:
`tenant-a/policy-01` moves to version 2 (`variants.json`, `variants/tenant-a-policy-01-v2.md`).
Version 1 becomes stale and is never visible to any principal. Version 2 changes the dispute
window from 60 to 75 calendar days and adds section 6 (escalation after 30 days). Its
snapshot fingerprint is recorded in `eval_v1_manifest.json`; a run on any other corpus is
refused. The fixed vectors already hold every version 2 chunk text (Week 06). The simulated
reranker scores are keyed by content hash, so the two changed version 2 chunks have no score
and get the default 0.0; that turned out to matter (see the Week 08 results report).

## `eval_v1.jsonl`

Exactly 30 labeled cases (`w08-c01` to `w08-c30`), one JSON object per line, in case ID
order.

| Field | Meaning |
| ----- | ------- |
| `case_id`, `dataset_version` | stable ID; `eval-v1` |
| `split` | `development` (21) or `holdout` (9), persisted and checked against the split algorithm |
| `group_id` | leakage group: the same question in other words, or the same query under another principal |
| `reused_from` | the Week 07 case it repeats (`w07-c01` to `w07-c20`), or null |
| `query`, `server_fixture_id` | the question and the key of a server-owned simulated principal; never a tenant or a permission |
| `family` | `direct`, `paraphrase`, `multi_document`, `version_conflict`, `unanswerable` or `unauthorized` |
| `scenario` | a finer label, for example `stale_version_trap`, `lexical_bait`, `partially_restricted` |
| `expected_access` | `permitted`, `partial` (only part of the full answer is accessible) or `denied` |
| `expected_outcome` | `answer` or `abstain` |
| `expected_sources` | version-bound source IDs this principal may read, each with a grade: 2 states the answer, 1 supports it (unlisted sources are 0); empty for an expected-empty case |
| `expected_facts` | exact single tokens the answer must contain (amounts, day counts), when deterministic |
| `forbidden_facts` | exact tokens the answer must not contain, for example the stale `60` |
| `rationale`, `uncertainty` | why the label is what it is, and how sure the author is |
| `source_verification` | `canonical_chunk_text_and_access_label` |

Coverage: 7 direct, 6 paraphrase, 4 multi-document, 3 version-conflict, 4 unanswerable and 6
unauthorized cases; 19 expect an answer, 9 are expected-empty (no accessible source), 2
expect abstention although evidence exists (conflicting or ambiguous rules). All 20 Week 07
cases are reused with the same query and principal; four were relabeled because their source
is now version 2. Ten cases are new.

**Annotation rules** (`eval-annotation-v1`). Labels are written from the canonical chunk
text and the manifest access label, never from retrieval output. An expected source must be
current and visible to the case's principal. A denied case records no source and no exposed
evidence, and its rationale deliberately does not name the denied document (a test scans
every label for out-of-scope document, source and chunk IDs). An exact fact is declared only
when it is one token that appears in the expected source. When a label is a judgment call,
`uncertainty` says so instead of forcing certainty.

**Split** (`stratified-group-exhaustive-v1`). Whole groups go to one split. Among every
subset of the 18 groups, the holdout is the one with exactly round(30% x 30) = 9 cases, every
family in both splits, and the smallest per-family deviation from 30%; ties are broken by the
SHA-256 of the group IDs. The search is exhaustive and needs no seed. Known limit: compound
questions (`w08-c29`, `w08-c30`) form their own groups although their evidence overlaps
single-fact cases.

## `eval_v1_manifest.json`

The freeze record: dataset SHA-256, case and split counts, per-family split counts, holdout
case IDs, the holdout digest (SHA-256 of the canonical JSON of the 9 holdout cases, labels
included), the development digest, the annotation rubric version, the corpus fingerprint and
the freeze metadata (frozen 2026-12-28, before any baseline or candidate run). It names no
source at all. The runner refuses any run when the dataset, the holdout membership or digest,
or the corpus differ. A test rebuilds the manifest with `dataset.build_manifest` and compares
it byte for byte. Changing a case, label, split or the corpus means a new dataset version
(`eval-v2`) with renewed review, never an edit of `eval-v1`.

## `eval_gate_v1.json`

The release gate configuration, frozen before any candidate holdout run: gate and metric
versions, `k` 3, the source-level unit, the precision denominator `min(k, returned_count)`
with an empty list counted as 0, nDCG gain `2**grade - 1` and discount `1 / log2(rank + 1)`,
the seven hard invariant IDs, one non-regression rule per gated metric, zero allowed per-case
answer regressions, no latency or cost threshold, and `judge: not_used`. Its SHA-256 is part
of every run fingerprint.

## `eval_answer_scripts_v1.json`

Scripted replies for the Week 04 `MockProvider` in the unchanged Week 07 format
(`grounded-answer-scripts-v1`), for the evaluation corpus: 16 answering scenarios with exact
quotes copied from the canonical chunks (every quote and every digit was checked when the
file was written, and the Week 07 validator checks them on every run), one deliberate
abstention for conflicting or ambiguous evidence, and the default abstention for every other
(principal, query) pair. Usage counts are null. These replies are written by hand: they show
how the pipeline and the checks behave, not how a model would answer.

## `eval_human_review_v1.json`

Six manually reviewed cases with a fixed rubric (`eval-human-rubric-v1`): retrieval
relevance, answerability, agreement with the dataset label, uncertainty, and for one case a
hand-written sample answer with a support label. The reviewer (`reviewer-1`) is the dataset
author, reviewing against the canonical text before any run; it is not an independent second
annotation. One disagreement is recorded (`w08-c06`) and the frozen label is kept. The
`w08-c17` sample answer is wrong, digit-free and cites a real chunk with an exact quote: the
provenance checks pass it and the human label is `unsupported` (a test confirms both). No
model judge ran.

## Reproducing

The dataset, manifest and scripts were written once with a throwaway helper that read chunk
IDs and texts from the evaluation corpus and checked every quote; the helper is not
committed. To check them, run `uv run --locked pytest -q tests/week08`: the tests validate
every label against the corpus, recompute the split and the manifest, and pin the dataset and
holdout digests. The demo prints the SHA-256 of every fixture it reads.
