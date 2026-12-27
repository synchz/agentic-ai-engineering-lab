# 0008: Offline-first RAG evaluation dataset and deterministic release gate

## Status

Proposed

## Context

Weeks 05 to 07 provide synthetic documents with version-bound chunk IDs
([ADR 0005](0005-manifest-bound-document-ids-and-structural-chunking.md)), trusted
server-side access filtering before any candidate is scored
([ADR 0006](0006-offline-first-vector-retrieval-and-access-filtering.md)), and hybrid
retrieval with a simulated reranker, context packing and evidence-validated answers from the
Week 04 scripted mock provider
([ADR 0007](0007-hybrid-retrieval-reranking-and-grounded-answers.md),
[ADR 0004](0004-offline-first-provider-contracts-and-structured-response-validation.md)).
Week 08 needs a reproducible way to measure retrieval and answer behavior, detect
regressions between a baseline and a candidate configuration, and gate a release, with no
paid service, no model, no judge and no network at runtime.

Two Week 07 findings shape the design. Retrieval gains can coexist with lexical false
positives: BM25 found the expected source in every answerable case but also returned
evidence for expected-empty questions. And citation, quote, digit and freshness validation
proves provenance, not semantic entailment: a wrong claim without a digit that cites a real
retrieved chunk with an exact quote passes.

## Decision

- **Dataset** (`fixtures/rag/eval_v1.jsonl`, `eval-v1`): 30 synthetic `EvaluationCase`
  lines with a stable ID, split, leakage group, query, server principal fixture key, family
  (`direct`, `paraphrase`, `multi_document`, `version_conflict`, `unanswerable`,
  `unauthorized`), scenario, expected access (`permitted`, `partial`, `denied`), expected
  outcome, expected sources with grades (2 or 1), exact and forbidden facts, rationale,
  uncertainty and source verification. A case cannot carry a tenant or a permission. All 20
  Week 07 cases are reused with the same query and principal and relabeled where needed; 10
  are new. Labels were written from canonical text before any run and are validated against
  the corpus (current, visible, fact in source, stale fact absent, no out-of-scope
  identifier).
- **Corpus** (`eval-corpus-v1`): the Week 05 manifest plus the trusted update of
  `tenant-a/policy-01` to version 2, so version conflicts are real (stale 60 days, current
  75). Fingerprint `163aa3f0a6a8197e0d73b26458a155d9095e088785cd113d1819c71e4c075f55`.
- **Split** (`stratified-group-exhaustive-v1`): whole leakage groups; an exhaustive search
  over the 18 groups picks the holdout with exactly 9 cases (30%), every family in both
  splits and the smallest per-family deviation, ties by SHA-256 of group IDs; 21
  development and 9 holdout cases. The persisted split must equal the algorithm.
- **Freeze** (`fixtures/rag/eval_v1_manifest.json`): dataset SHA-256
  `d9ca261edd460e3ea2773b2f3ac0c9380219e313efb1cbffbda80e8ffcfc3364`, holdout IDs and
  holdout SHA-256 `46c935b522c757bdf3b62dce0593e56f3991428b6fe3b45847268f083f9507db`
  (canonical JSON of the holdout cases, labels included), corpus fingerprint, freeze date
  2026-12-28. Every run re-verifies them and refuses on any difference. A change is a new
  dataset version.
- **Retrieval metrics** (`eval-metrics-v1`, standard library): source-level unit, `k` 3,
  ranks from 1, exact IDs, repeats counted once (the Week 07 `source_ids` rule). Recall@k
  micro (sum of hits / sum of expected); Precision@k, MRR, hit rate@k and nDCG@k as means
  over the answerable retrieval cohort; precision denominator `min(k, returned_count)` with
  an empty list defined as 0; nDCG gain `2**grade - 1`, discount `1 / log2(rank + 1)`, ideal
  from the same case's grades. Expected-empty cases are excluded from every retrieval
  denominator and reported in the abstention cohort, with a count of how many still received
  retrieved evidence. Numerators and denominators are always reported; an empty cohort is
  `not applicable`.
- **Answer metrics** (deterministic): every output citation is re-validated against the
  exact evidence pack and the current scope, and the Week 07 `validate_reply` runs again;
  correct answer = valid citations + an expected source cited + declared exact facts present
  + no stale fact; false answers, unnecessary abstentions and correct abstentions per cohort
  (expected answer, expected-empty, abstain with conflicting evidence); citation validity per
  reply (the validator keeps no rejected reply text, so citations of a rejected reply cannot
  be counted); citation coverage; exact-fact accuracy; and a count of provenance-only answers
  (no declared fact, so correctness rests on provenance alone). A 13-category failure
  taxonomy in pipeline order classifies each case.
- **Runner** (`evaluation/rag_runner.py`): extends the Week 07 harness. Every case goes
  through the released `GroundedAnswerService.answer` with a server-built `RequestContext`,
  plus a repeat `select` that must reproduce the selection. A `RunFingerprint` holds the
  dataset, split digest, case IDs, corpus, principal directory digest, `k`, provider mode,
  fixture digests, metric and gate versions and the configuration hash. Rows hold IDs,
  labels and counts only. Logs captured per case are scanned for out-of-scope identifiers
  and hidden statistics. Typed pipeline errors become explicit runner-error rows. Measured
  local wall time (`time.perf_counter`) is kept out of the result digest. Token usage is `not
  available` and cost `not applicable` for the scripted mock.
- **Configurations**: baseline `w07-default-hybrid-rerank` is the released Week 07
  `PipelineConfig()`; the candidate `w08-candidate-hybrid-no-rerank` turns the simulated
  rerank step off (mode `hybrid`) and was chosen on the development split only. Four
  development probes (pool 10, MMR, a 120-character budget, vector only) are diagnostics.
- **Release gate** (`fixtures/rag/eval_gate_v1.json`, `evaluation/release_gate.py`): a pure
  function. Seven hard invariants on both runs: no unauthorized exposure (including logs and
  rows), valid output citations, no false answer on an expected-empty case, correct exact
  facts and no answer on a case labeled abstain, comparable inputs, holdout integrity
  (frozen holdout, no tuning on it) and complete results. Non-regression on the holdout:
  each retrieval metric at least the baseline (float tolerance 1e-12), correct answers and
  correct abstentions at least the baseline, false answers at most the baseline, and zero
  per-case answer regressions. Retrieval case regressions are always reported. If the
  baseline breaks a hard invariant, the gate is blocked. Latency and cost have no threshold.
- **Human review**: six cases with a fixed rubric, reviewed by the dataset author against
  canonical text before any run (not an independent second annotation), with one recorded
  disagreement and one provenance-valid but unsupported sample answer.
- **Lab release versus candidate adoption** (amended Definition of done, brief revision
  r2): these are two separate decisions. The Week 08 evaluation lab is released on the
  harness and the gate working correctly and reporting the real result; release does not
  require the evaluated candidate to pass the gate. A release gate is successful when it
  correctly distinguishes acceptable candidates from unacceptable candidates. Candidate
  adoption is permitted only after a candidate passes all frozen holdout thresholds and hard
  invariants without answer regressions. A rejected candidate stays recorded as rejected,
  with its configuration, holdout results, failed thresholds and reasons, and the released
  Week 07 baseline remains the default configuration. A failed candidate never becomes the
  default through documentation, configuration or release packaging.
- **Annotation provenance**: labels and the human review are single-author and are never
  represented as independent annotation or inter-annotator agreement. An independent second
  annotation is deferred to `eval-v2`.
- **No judge**: no model judge exists in the code; nothing can switch one on. An optional
  judge would need explicit owner consent and a budget, an isolated adapter outside the
  default tests, demo and CI, and a comparison against the human subset; it would never be
  ground truth.

## Alternatives considered

- **A required RAGAS or DeepEval dependency.** Rejected: new packages, version churn and
  model-backed metrics for what is a few hundred lines of transparent standard-library code;
  most of their answer metrics need a model or embeddings, which would break the offline
  rule.
- **A live LLM judge as release authority.** Rejected: cost, keys and network; position,
  style and self-preference bias; non-determinism; and no ground truth. Deterministic checks
  are preferable for IDs, amounts and dates.
- **Tuning on the holdout.** Rejected: the holdout would no longer be an unbiased final
  check. The gate refuses a configuration that declares holdout tuning, and a changed
  holdout is a new dataset version.
- **Labels generated from retrieval output.** Rejected: the system would grade itself, and
  every retrieval miss would become a correct label.
- **One aggregate score.** Rejected: it hides answer regressions behind retrieval gains and
  hides the denominators; retrieval and answer metrics stay separate.
- **Treating empty expected sources as perfect (or zero) recall.** Rejected: both inflate or
  deflate averages with cases where recall is undefined; they are evaluated for abstention
  instead.
- **Post-retrieval access filtering in the evaluator.** Rejected: denied text would be
  scored, packed or seen by the generator; the evaluator only counts exposure that the
  pipeline must already prevent.
- **Mock token or cost estimates.** Rejected: the mock reports no usage; inventing numbers
  would look like a measurement.

## Trade-offs

- A small labeled dataset (30 cases, 9 holdout) is inspectable but not statistically
  representative; the gate is an engineering guardrail, not a confidence interval.
- Deterministic metrics are repeatable but cannot judge semantic faithfulness; a
  provenance-only answer can be wrong.
- The source-level unit matches the labels but hides chunk-level ranking: in the
  development run, the baseline found the right source for `w08-c01` but not the chunk its
  scripted reply cited, so the miss showed only in the answer metrics.
- Manual review adds effort and subjectivity; one author wrote labels, scripts and the
  review.
- Strict non-regression is conservative: it blocked the candidate on the holdout because
  nDCG@3 fell on one case while every answer was unchanged.
- A frozen holdout protects the evaluation but must be versioned when revised, and once it
  has been seen, a new candidate needs a new holdout to be judged without bias.
- No judge keeps the default path offline and free but leaves semantic assessment to
  humans.

## Consequences

The recorded holdout decision for the named candidate is **fail** (nDCG@3 1.0000 to 0.9885
on `w08-c12`; all other thresholds and all hard invariants pass), so the no-reranker
candidate is **rejected**, it is not adopted and the Week 07 default remains the
configuration. The demo exits with status 3 for a failed gate. The original brief's
candidate-passing criterion was not met; under the amended criteria above, that result does
not prevent release of the evaluation lab, and it is not reclassified as a pass.

Engineering status labels: evaluation harness **Implemented**; release gate
**Operational**; no-reranker candidate **Rejected**; Week 07 baseline **Default retained**;
independent annotation **Deferred to eval-v2**; live provider evaluation **Not run**. These
are engineering states, not learner completion or publication approval.

Follow-up `eval-v2` (documented, not part of Week 08): corrected simulated reranker scores
for the version 2 chunks or revised chunk-level labels; resolution of the `w08-c01` and
`w08-c06` inconsistency; an independent second annotation; a new dataset version with a
newly frozen holdout; tuning on development data only; a fresh holdout evaluation; and
adoption only after all frozen thresholds and hard invariants pass. The observed `eval-v1`
holdout is not reused as an untouched holdout. Week 09 can reuse the dataset, runner and
gate contracts. See [reports/week08/results.md](../../reports/week08/results.md).
