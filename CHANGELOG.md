# Changelog

All notable changes to this project are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- Project skeleton with tooling (uv, ruff, pytest) and CI.
- Week 01: typed `Transaction` model with validation, exact `Decimal` amount parsing and per-currency totals.
- Week 01: strict CSV import that returns valid records alongside per-row errors, with duplicate id detection.
- Week 01: simulated async merchant lookup with per-call timeouts, `TaskGroup` fan-out and clean cancellation.
- Week 01: demo (`uv run python -m labs.week01.demo`), synthetic transactions fixture, lab README and results.
- ADR 0001: Python package layout and money model.
- Week 02: typed FastAPI service (`agentic_ai_lab.api`) with `GET /health`,
  `POST /transactions/import`, `GET /transactions/{transaction_id}` and `GET /merchants/{name}`,
  strict Pydantic models and one documented error envelope for every error.
- Week 02: SQLite repository with one atomic transaction per import, sha256 payload
  fingerprints, idempotent retries (201, then 200) and 409 conflicts.
- Week 02: HTTPX merchant client with connect and read timeouts and capped retries for GET on
  connect errors, 502 and 503, mapped to 503 and 504 responses.
- Week 02: demo API key check through `LAB_API_KEY` and `X-API-Key`; protected endpoints
  return 503 when it is unset.
- Week 02: demo (`uv run python -m labs.week02.demo`), generated `docs/openapi-week02.json`,
  lab README, results and ADR 0002 on API contracts and idempotency.
- `parse_transactions_csv(text)`, the single CSV parser used by `load_transactions(path)`.
- Runtime dependencies: FastAPI, Pydantic, HTTPX and Uvicorn.
- Week 03: `agentic_ai_lab.models` with a labeled synthetic merchant pairs
  fixture, a seeded group-level train, validation and test split, a fixed normalized
  equality rule and confusion matrix metrics that report undefined precision or recall as
  undefined.
- Week 03: pure Python Jaccard overlap, overflow-safe cosine similarity, a stable
  softmax and seeded sampling, with a NumPy cosine for comparison.
- Week 03: a local WordPiece tokenizer `lab-wordpiece-v1` built from a
  hand-written vocabulary with `labs/week03/build_tokenizer.py`, committed as
  `fixtures/synthetic/week03/tokenizer.json` with a pinned SHA-256 digest.
- Week 03: NumPy scaled dot-product attention with an optional causal mask on
  fixed matrices.
- Week 03: lexical vs hand-authored illustrative vector ranking with hit@k,
  precision@k and recall@k, and a deliberately misleading near match.
- Week 03: demo (`uv run python -m labs.week03.demo`), lab README, results and
  ADR 0003 on deterministic CPU-only tokenization and illustrative vectors.
- Runtime dependencies: `tokenizers` and `numpy`.
- Week 04: typed async provider contract in `agentic_ai_lab.models.provider`
  (messages, ordered content blocks, request, result with normalized stop reasons, usage that
  keeps unreported counts unknown, fixed-message provider errors) and a deterministic scripted
  `MockProvider` with per-instance state and explicit exhaustion.
- Week 04: versioned prompts `vague-v1` and `evidence-only-v1` that keep evidence
  as JSON data, ten paired synthetic prompt cases and a scripted `compare_prompts` report.
- Week 04: strict `Explanation` validation (JSON syntax with duplicate-key
  rejection, strict schema, exact evidence membership), stop-reason precedence, one bounded
  repair, abstention reason codes and one read-only `lookup_evidence` tool.
- Week 04: normalized stream events with a terminal boundary and cancellation,
  and a finite retry policy with backoff and a call budget and deadline shared per explanation.
- Week 04: runtime dependency `anthropic==2.23.0`
  (Apache-2.0, the official Claude Python SDK), locked in `uv.lock` with its new transitive
  packages `docstring-parser` 0.18.0, `jiter` 0.21.0 and `sniffio` 1.3.1. It is imported only
  when the optional adapter is constructed.
- Week 04: optional Claude Messages adapter in
  `agentic_ai_lab.models.claude_provider` (`ClaudeConfig` with explicit key, model and
  timeout and a secret-safe repr; `ClaudeProvider` with SDK retries disabled, explicit
  timeout, request/response/usage/stop-reason/stream mapping, fail-closed handling of
  unsupported blocks and stop reasons, and fixed-code error mapping without exception
  chains). Tested offline only, through `httpx2.MockTransport`; no live call was made.
- Week 04: local mock-only `POST /explain`, enabled with
  `create_app(..., enable_explain=True)` and on the module-level app; the default
  `create_app(settings)` API is unchanged.
- Week 04: demo (`uv run python -m labs.week04.demo`), synthetic fixtures, lab
  README, test plan, results and ADR 0004.
- Week 05: `agentic_ai_lab.rag` document contract in
  `rag/documents.py`: strict `ManifestEntry` and `PolicyManifest` validation, `Document`,
  `Section`, `Chunk` and `SourceLocator`, stable tenant-scoped document keys, version-bound
  source URIs and chunk IDs, and typed ingestion errors with stable codes in `rag/errors.py`.
- Week 05: parsers for Markdown (heading sections), plain text
  (paragraphs) and a minimal standard-library text-layer PDF reader (page sections), with
  visible UTF-8, BOM, line-ending and NFC normalization and typed failures for unsupported,
  empty, oversized, malformed and scanned input.
- Week 05: `FixedSizeChunker` (300 characters, 60 overlap) and
  `StructuralChunker` (whole paragraphs up to 400 characters within one section), exact source
  offsets and `chunk_stats` for the comparison.
- Week 05: in-memory `DocumentIndex` with a format allowlist,
  a 32 KiB size limit, hash checks against the manifest, deduplication, version updates that
  remove stale chunks, delete, block, reconciliation and a fingerprinted snapshot; access
  filtering by tenant and access label before any chunk text is returned (`rag/access.py`).
- Week 05: ten fictional policies for two tenants with a
  versioned manifest, nine negative-test variants and three tiny PDF fixtures built by
  `labs/week05/build_pdf_fixtures.py`; `.gitattributes` keeps those bytes unconverted.
- Week 05: demo (`uv run python -m labs.week05.demo`), lab
  README, results and ADR 0005.
- Week 05: manifest paths containing NUL or other control
  characters (U+0000-U+001F, U+007F) are rejected during manifest validation. Filesystem path
  errors in `read_source` (embedded NUL, a name too long, permission denied, a symlink loop)
  raise the typed `SourceUnreadableError` (code `source_unreadable`), so batch ingestion
  reports the entry and continues with the others. The reader checks the file with an
  explicit `stat()` instead of `Path.is_file()`, so a permission error is never reported as
  `source_not_found`; a missing file, a path through a file, or a directory stays
  `source_not_found`.
- Week 06: embeddings and vector retrieval
  ([feature note](docs/features/w06-embeddings-vector-retrieval.md)). `rag/embeddings.py`
  with a strict `EmbeddingSpec` (model, revision, dimension, cosine, normalization, separate
  query and document encoders), vector validation and a `FixedVectorEmbedder` over the
  committed illustrative fixture `fixtures/rag/fixed_vectors.json` (built openly by
  `labs/week06/build_fixed_vectors.py`); incompatible specs are refused even at equal
  dimension.
- Week 06: metadata-only vector stores in `rag/vector_store.py`: an exact
  `InMemoryVectorStore` (default) and a local persistent `ChromaVectorStore` (optional extra),
  both filtering by the trusted scope and the current chunk allowlist before candidates exist,
  and never storing or returning chunk text.
- Week 06: `rag/retrieval.py` with a complete, verified sync from the Week 05 index (ready
  marker with the snapshot fingerprint and spec identity), a scoped `RetrievalService` that
  fails closed on stale indexes and contract-breaking backend results, typed metadata-only
  `SearchHit` and `RetrievalResult` with explicit `no_evidence`, and `rag/identity.py` with
  `RequestContext` and server-owned simulated principals (a local simulation, not
  authentication).
- Week 06: local opt-in `POST /retrieve`, enabled with
  `create_app(..., enable_retrieve=True)` or an injected `retrieval_service`; the principal
  is fixed by the server. The default `create_app(settings)` API and the module-level app are
  unchanged.
- Week 06: 15 labeled cases in `fixtures/rag/retrieval_dev.jsonl` and a lexical versus dense
  comparison in `rag/retrieval_experiment.py`; demo
  (`uv run python -m labs.week06.demo`, optional `--store chroma`), lab README, results and
  ADR 0006.
- Optional dependency extra `chroma = ["chromadb==1.5.9"]` (Apache-2.0), locked in `uv.lock`
  with 56 new packages; not installed by `uv sync --locked`. No default dependency changed.
- Week 06: log-capture regression tests in
  `tests/week06/test_retrieval_logging.py` for dense retrieval, lexical retrieval and
  no-evidence outcomes; service-boundary tests for non-finite and out-of-range candidate
  scores with both backends; Chroma contract tests for malformed and inconsistent query
  results and malformed stored rows, through the store, the service and the API.
- Week 06: Chroma and exact-store
  contract tests for authoritative metadata and canonical cosine inconsistencies in
  candidates below the threshold (generic 503, no partial result, no text resolved), tests
  for the complete-result `validate` hook, and overflow tests for integers too large for a
  float as similarity, threshold and distance.
- Week 07: hybrid retrieval, reranking and grounded answers
  ([feature note](docs/features/w07-hybrid-retrieval-reranking-grounded-answers.md)).
  `rag/lexical.py` with the documented tokenizer `bm25-nfc-casefold-joined-alnum-v1`
  (identifiers such as `10,000.00` stay one token) and a standard-library BM25 (`k1` 1.2,
  `b` 0.75) whose statistics come only from the chunks the trusted scope may see.
- Week 07: `rag/hybrid.py` runs the Week 06 dense service and BM25 under the same scope and
  allowlist, validates every dense hit and sparse candidate before any cut, fails closed on
  a failed branch or an index change, and fuses ranks with reciprocal rank fusion (`k` 60,
  exact fractions, chunk ID tie-break); native cosine and BM25 scores are kept separate.
- Week 07: `rag/reranking.py` with a `Reranker` protocol, the SIMULATED `FixtureReranker`
  over `fixtures/rag/reranker_scores.json`, bounded pool validation (whole output rejected
  on a duplicate, unknown, out-of-pool, mismatched, non-finite or out-of-range item) and
  greedy MMR with reciprocal-rank relevance and Week 06 document-vector redundancy.
- Week 07: `rag/query_rewriting.py` with bounded fixture variants
  (`fixtures/rag/query_variants.json`) that must keep every identifier, amount, month and
  declared phrase, all retrieved under the identical trusted scope; `rag/context.py` with
  deterministic packing within a character budget (not a token count), deduplication and
  safe clipping that keeps citation identity.
- Week 07: `rag/answer.py` with the evidence-only prompt `grounded-evidence-only-v1`, the
  strict `grounded-answer-v1` reply schema, the Week 04 scripted `MockProvider` with replies
  in `fixtures/rag/answer_responses.json`, citation membership, exact quote, digit support and
  freshness checks, explicit abstention reasons, and `GroundedAnswerService`.
- Week 07: local opt-in `POST /answer`, enabled with `create_app(..., enable_answer=True)`
  or an injected `answer_service`; the principal is fixed by the server. The default
  `create_app(settings)` API, the module-level app and `POST /retrieve` are unchanged.
- Week 07: 20 labeled cases in `fixtures/rag/hybrid_dev.jsonl` (15 reused from Week 06) and
  a vector-only, BM25-only, hybrid and simulated-rerank comparison in
  `rag/hybrid_experiment.py` with explicit denominators, a reproducible digest and separate
  measured local stage timings; demo (`uv run python -m labs.week07.demo`, `--no-timings`
  for byte-identical output), lab README, results and ADR 0007.
- Week 07: tests in `tests/week07/`, including log-capture regression tests for BM25,
  hybrid retrieval, reranking, context packing, answers, abstentions and the API.
- Week 08: RAG evaluation and release gate, in review
  ([feature note](docs/features/w08-rag-evaluation-release-gate.md)). New package
  `agentic_ai_lab.evaluation`, standard library only.
- Week 08: `evaluation/dataset.py` with the strict `EvaluationCase` contract, label
  validation against the corpus and the server-owned principals, the evaluation corpus
  `eval-corpus-v1` (Week 05 manifest plus the trusted version 2 update of
  `tenant-a/policy-01`), the deterministic group split `stratified-group-exhaustive-v1` and
  the frozen holdout check; 30 synthetic cases in `fixtures/rag/eval_v1.jsonl` (21
  development, 9 holdout; all 20 Week 07 cases reused) frozen by
  `fixtures/rag/eval_v1_manifest.json`.
- Week 08: `evaluation/retrieval_metrics.py` (Recall@k, Precision@k, MRR, hit rate@k and
  nDCG@k with numerators, denominators and explicit empty-set rules) and
  `evaluation/answer_metrics.py` (citation re-validation with the Week 07 validator,
  abstention, exact and stale facts, provenance-only answers and a 13-category failure
  taxonomy).
- Week 08: `evaluation/rag_runner.py`, a baseline versus candidate runner over the released
  Week 07 `GroundedAnswerService` with run fingerprints, safe per-case rows, per-case log
  capture and leak scans, explicit runner errors and measured local timings outside the
  digest; `evaluation/release_gate.py` with the versioned gate configuration
  `fixtures/rag/eval_gate_v1.json`, seven hard invariants and frozen non-regression rules.
- Week 08: scripted replies `fixtures/rag/eval_answer_scripts_v1.json` (Week 07 format) and a
  six-case human review `fixtures/rag/eval_human_review_v1.json`; no model judge.
- Week 08: demo (`uv run python -m labs.week08.demo`, `--no-timings` for byte-identical
  output; exit status 3 when the release gate fails), lab README, results, ADR 0008,
  `docs/architecture/rag-flow.md` and tests in `tests/week08/`, including access-boundary
  and log-capture regression tests.
- Pull request template `.github/pull_request_template.md` with the feature note sections.

### Changed

- Week 08: `.gitignore` ignores `eval-runs/`, the raw output directory of the Week 08 demo.
- Week 07: `reports/week06/results.md` rewraps the code-status bullet under Labels; its
  wording is unchanged. No other Week 06 file changed.
- Week 06 (review fixes): the Week 05 `visible_chunks` log line records only the principal
  and its visible chunk count; the `hidden_chunks` field is removed. Access filtering and
  returned chunks are unchanged.
- Week 06 (review fixes): `VectorCandidate` rejects a similarity that is not a finite number
  in [-1, 1] (within the documented 1e-5 tolerance), and `RetrievalService` checks every
  candidate's type and score again, so NaN and infinite scores fail closed as
  `backend_inconsistent`. `RetrievalService` validates `min_score` on construction with the
  store rule.
- Week 06 (review fixes): `ChromaVectorStore.query` validates the complete result (shape,
  lengths, no documents or vectors, unique IDs inside the allowlist, metadata, spec, tenant,
  access label and distance) before the threshold, and raises `BackendResultError` with no
  partial result. `ChromaVectorStore.records` rejects malformed stored rows and invalid
  vectors with `BackendResultError`, and verification reports them as
  `backend_inconsistent`.
- Week 06 (second-round review fixes): `VectorStore.query` accepts an optional `validate`
  callable that each store calls once with the complete scoped result before applying
  `min_score` and `top_k`. `RetrievalService` uses it to check every candidate, including
  candidates below the threshold, against the Week 05 projection and the exact cosine, and
  fails closed as `backend_inconsistent` if the check fails or was not run. Backend
  predicates and the effective threshold are unchanged.
- Week 06 (second-round review fixes): `is_valid_similarity`, `check_min_score` and the
  Chroma distance conversion report an integer too large for a float as their existing typed
  validation error instead of raising `OverflowError`.
- Week 06 status docs (`README.md`, `docs/weekly-index.md`, `labs/week06/README.md`) mark
  Week 06 as In review, not released, with checkout steps for before and after tagging.
- Default pytest runs exclude tests marked `live`; opt in with `uv run pytest -m live`.
- API title is now "Agentic AI Lab: transactions and explain API" and the description
  mentions the optional Week 04 `POST /explain` route; `docs/openapi-week02.json` was
  regenerated (only `info` changed). No endpoint, schema or status code changed.
- Week 01 models and CSV parsing moved to `agentic_ai_lab.foundations`. The `labs.week01`
  modules re-export them, so existing imports keep working.
