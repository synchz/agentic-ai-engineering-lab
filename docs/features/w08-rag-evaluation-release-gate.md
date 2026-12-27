# W08: RAG evaluation and release gate

Status: **Released** as [week-08](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-08) (pull request #14, merge commit `4ab982a`).

## Requirement

Build a reproducible, offline evaluation harness for the released Week 07 retrieval and
grounded-answer pipeline. Evaluate retrieval quality and answer quality separately on a
versioned dataset of at least 30 synthetic labeled questions (direct, paraphrase,
multi-document, version-conflict, unanswerable and unauthorized cases) with stable IDs,
expected sources and graded relevance, expected outcomes and access, and a deterministic
development and frozen holdout split. Compare a baseline configuration with a candidate on
identical inputs and enforce a deterministic release gate with hard safety invariants and
frozen non-regression thresholds on the holdout. The application stays the authority for
identity, permissions, current versions and source resolution; unauthorized evidence always
fails the gate. No new dependency, no model, no judge, no key and no network at runtime.

## Use cases

- A reviewer loads `eval-v1`, sees every label validated against the corpus and the
  server-owned principals, and watches a changed holdout label being refused.
- A learner hand-calculates Recall@k, Precision@k, MRR, hit rate and nDCG for a three-item
  ranking and checks the code against it, including empty and duplicate cases.
- A developer compares the Week 07 default with a candidate on the development split, reads
  per-case improvements and regressions, and runs probes (pool size, MMR, a tight context
  budget, vector only) without touching the holdout.
- A release owner runs the frozen holdout once per configuration and reads a pass or fail
  decision with every hard invariant, every threshold, every case change and every reason.
- A security reviewer confirms that no row, raw file, gate output or log record of a case
  names evidence outside that case's scope, and that an injected false answer or a leaking
  retriever blocks the gate.

## Acceptance criteria

- At least 30 unique cases load strictly; every family is present in both splits; malformed
  labels, duplicate or unordered IDs, dangling or inaccessible sources, facts missing from
  their source, out-of-scope identifiers in labels, reuse mismatches and group conflicts are
  rejected with a typed `DatasetError`.
- The split is deterministic (21 development, 9 holdout), group-aware and equal to the
  algorithm; holdout membership or digest changes, dataset edits and corpus changes refuse
  every run.
- Every retrieval metric matches a hand calculation, reports numerator and denominator, uses
  exact IDs and counts repeats once; no-hit, empty-returned, fewer-than-k, multiple-relevant,
  tie, after-k, no-positive-relevance and empty-expected cases follow the documented rules;
  empty-expected cases never enter a retrieval denominator.
- Invented, unretrieved, restricted, other-tenant, stale and wrong-quote citations fail
  closed; output citations are re-validated; wrong exact facts, stale facts, false answers,
  unnecessary abstentions and answers on conflicting cases are classified; the
  provenance-is-not-entailment limitation is kept as a test.
- Baseline and candidate fingerprints are equal except the configuration; every case and
  denominator is accounted for; repeat runs reproduce the digest; timings stay out of the
  digest; usage is `not available` and cost `not applicable`; typed pipeline errors are
  explicit runner errors.
- The gate is pure and deterministic; each hard invariant blocks on its own whatever the
  aggregates; each threshold follows its rule; per-case answer regressions and baseline hard
  failures block; undefined metrics are `not applicable`.
- At least five human-reviewed cases with a rubric, uncertainty and disagreements; no judge
  call, key or network; nothing can switch a judge on.
- Both retrieval branches of every case see exactly the case's visible chunks; no denied
  text is resolved; nothing outside a case's scope appears in rows, raw JSON, gate output,
  demo output or principal-scoped logs; scoped logs are unchanged when only hidden documents
  change.
- The demo runs offline, is deterministic outside its timing section, writes ignored raw
  results and exits nonzero when the gate fails.
- Weeks 01 to 07 tests and demos still pass; `pyproject.toml`, `uv.lock` and the CI workflow
  are unchanged.

## What was implemented

- `src/agentic_ai_lab/evaluation/dataset.py`: `EvaluationCase`, `ExpectedSource`,
  `load_dataset`, `build_eval_corpus` (`eval-corpus-v1`), `validate_dataset`,
  `assign_splits` (`stratified-group-exhaustive-v1`), `split_digest`, `DatasetManifest`,
  `build_manifest`, `verify_frozen`, `load_frozen_dataset`, the human review models and
  `DatasetError` (a `FixtureError` with a stable `code`).
- `src/agentic_ai_lab/evaluation/retrieval_metrics.py` (`eval-metrics-v1`): `recall_at_k`,
  `precision_at_k`, `reciprocal_rank`, `hit_at_k`, `dcg_at_k`, `ideal_dcg_at_k`,
  `ndcg_at_k`, `score_case` and `aggregate` with micro recall, mean precision, MRR, hit rate
  and nDCG, plus separately named macro recall and pooled precision.
- `src/agentic_ai_lab/evaluation/answer_metrics.py`: `revalidate_citations` (reruns the
  Week 07 `validate_reply`), `check_answer`, the 13-category `TAXONOMY`, `classify` and
  `aggregate_answers` with explicit cohorts.
- `src/agentic_ai_lab/evaluation/rag_runner.py`: `EvalConfig` with SHA-256,
  `BASELINE_CONFIG` (the Week 07 default), `CANDIDATE_CONFIG` (`w08-candidate-hybrid-no-rerank`),
  four `DEVELOPMENT_PROBES`, `EvaluationHarness`, `RunFingerprint`, safe `CaseRow`,
  `RunSummary`, `EvaluationRun` with a digest, `RunTimings`, per-case log capture and the
  leak scan.
- `src/agentic_ai_lab/evaluation/release_gate.py` (`eval-gate-v1`): `GateConfig`,
  `load_gate_config`, `evaluate_gate`, `compare_metrics`, `hard_invariant_failures`,
  `case_changes` and `GateResult` with a digest.
- Fixtures: `fixtures/rag/eval_v1.jsonl` (30 cases), `eval_v1_manifest.json`,
  `eval_gate_v1.json`, `eval_answer_scripts_v1.json` (Week 07 script format) and
  `eval_human_review_v1.json` (6 reviewed cases), documented in `fixtures/rag/README.md`.
- `labs/week08/demo.py` (exit 0 pass, 3 failed gate, 1 error, 2 usage), the beginner guide
  `labs/week08/README.md`, `reports/week08/results.md`,
  [ADR 0008](../adr/0008-rag-evaluation-dataset-and-release-gate.md) and
  [docs/architecture/rag-flow.md](../architecture/rag-flow.md).
- `.gitignore` ignores `eval-runs/` (the demo's raw output). No dependency, lockfile or CI
  change; no earlier fixture, module or route changed.

## Release criteria and status labels

The Definition of done was amended (brief revision r2, recorded in
[ADR 0008](../adr/0008-rag-evaluation-dataset-and-release-gate.md)) to separate release of
the evaluation lab from adoption of a candidate:

- Week 08 lab release depends on the harness and the gate working correctly and reporting the
  real result; it does not require the evaluated candidate to pass the gate. A release gate
  is successful when it correctly distinguishes acceptable candidates from unacceptable
  candidates.
- Candidate adoption is permitted only after a candidate passes all frozen holdout
  thresholds and hard invariants without answer regressions.
- The no-reranker candidate stays recorded as rejected (holdout nDCG@3 1.0000 to 0.9885).
  The released Week 07 baseline remains the default configuration.
- The original candidate-passing criterion was not met, and it is not claimed as met.
- Labels and the six human-reviewed cases are single-author; they are not independent
  annotation.

| Item | Status |
| ---- | ------ |
| Evaluation harness | Implemented |
| Release gate | Operational |
| No-reranker candidate | Rejected |
| Week 07 baseline | Default retained |
| Independent annotation | Deferred to eval-v2 |
| Live provider evaluation | Not run |

These are engineering states, not learner completion or publication approval. The Week 08
code status is **Released** as [week-08](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-08).

## Out of scope and known limits

- The recorded holdout gate **fails** for the named candidate (nDCG@3 1.0000 to 0.9885 on
  `w08-c12`; answers unchanged), so the candidate is rejected and not adopted. The holdout
  has now been seen; judging a new candidate without bias needs a new dataset version.
- Citation, quote, digit and freshness checks prove provenance, not semantic entailment. A
  wrong claim without a digit that cites a real retrieved chunk with an exact quote passes
  (`w08-c17` sample); such answers are counted as provenance-only, never as faithful.
- Source-level metrics can hide chunk-level ranking problems (the `w08-c01` development
  finding was visible only in the answer metrics).
- 30 synthetic cases and a 9-case holdout by one author; labels, scripts and the human
  review are not independent; one recorded labeling inconsistency (`w08-c01` versus
  `w08-c06`). Not a statistical sample and no confidence interval.
- Illustrative fixed vectors (most new queries get an empty dense branch), a simulated
  reranker (no scores for the two changed version 2 chunks), scripted mock generation and
  local simulated principals. A live provider and a model judge were **NOT_RUN**.
- Measured timings are local Python harness times, not model or production latency; no
  token or cost figure exists.

## Tests and evidence

- `tests/week08/`: `test_dataset.py`, `test_metrics.py`, `test_answer_metrics.py`,
  `test_rag_runner.py`, `test_release_gate.py`, `test_access_boundary.py`,
  `test_w08_logging.py` and `test_week08_demo.py`. Every test blocks Python-level network
  connections and removes any provider key from the environment.
- Commands, counts, the per-case holdout comparison, the gate decision, timing methodology
  and limits are recorded in [reports/week08/results.md](../../reports/week08/results.md),
  the source of the observed numbers.
- Code status: **Released** as [week-08](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-08). Learner status and
  publication status are tracked separately and are not implied by this note.

## Follow-ups

- `eval-v2` (documented follow-up, not part of Week 08): corrected simulated reranker scores
  for the version 2 chunks or revised chunk-level labels; resolution of the `w08-c01` and
  `w08-c06` inconsistency; an independent second annotation; a new dataset version with a
  newly frozen holdout; tuning on development data only; a fresh holdout evaluation; and
  adoption only after all frozen thresholds and hard invariants pass. The observed `eval-v1`
  holdout is not reused as an untouched holdout.
- Optional, only with explicit owner consent and a budget: an isolated model-judge adapter
  compared against the human subset, never part of the default tests, demo or CI.
